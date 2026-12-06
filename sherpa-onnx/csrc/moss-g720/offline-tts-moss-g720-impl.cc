#include "offline-tts-moss-g720-impl.h"
#include "sentencepiece_processor.h"

#include "moss_g720.h"
#include "sherpa-onnx/csrc/moss-audio.h"

#include <mutex>

namespace sherpa_onnx {
struct OfflineTtsMossG720Impl::Impl {
  explicit Impl(const std::string& model_dir) : engine(model_dir) {
    const auto status = tokenizer.LoadFromSerializedProto(
        transai::aot::File::Open(model_dir)->Text("tokenizer/tokenizer.model"));
    if (!status.ok()) throw std::runtime_error(status.ToString());
  }

  std::mutex lock;
  ::moss::gpu::MossG720 engine;
  sentencepiece::SentencePieceProcessor tokenizer;
  std::vector<float> reference;
  int reference_sample_rate = 0;
};

OfflineTtsMossG720Impl::OfflineTtsMossG720Impl(const std::string& model_dir, int32_t /*num_threads*/)
    : instance_(std::make_unique<Impl>(model_dir)) {}
OfflineTtsMossG720Impl::~OfflineTtsMossG720Impl() = default;

GeneratedAudio OfflineTtsMossG720Impl::Generate(
    const std::string& text, const GenerationConfig& config, GeneratedAudioCallback callback) const {
  auto& state = *instance_;
  std::lock_guard<std::mutex> guard(state.lock);
  if (text.empty() || config.reference_sample_rate <= 0 || config.reference_audio.empty() ||
      config.reference_audio.size() > uint64_t(config.reference_sample_rate) * 16)
    throw std::invalid_argument("MOSS requires text and a reference of up to 16 seconds");
  std::vector<int> ids;
  const auto tokenization = state.tokenizer.Encode(text, &ids);
  if (!tokenization.ok() || ids.empty()) throw std::invalid_argument("MOSS could not tokenize the text");
  auto chunks = moss::ChunkTokens(ids);

  if (state.reference_sample_rate != config.reference_sample_rate || state.reference != config.reference_audio) {
    state.reference_sample_rate = 0;
    auto stereo = moss::PlanarReference(config);
    state.engine.PrepareReference(stereo.data(), stereo.size() / 2);
    state.reference = config.reference_audio;
    state.reference_sample_rate = config.reference_sample_rate;
  }

  ::moss::gpu::PcmCallback stream;
  std::vector<float> mono;
  if (callback) {
    stream = [&](const float* pcm, size_t frames) {
      moss::CopyMono(pcm, frames, mono);
      return callback(mono.data(), static_cast<int32_t>(frames), 0.f) != 0;
    };
  }
  std::vector<int32_t> pauses(chunks.size() - 1, moss::kChunkPauseSamples);
  const auto audio = state.engine.Generate(chunks, pauses, moss::Seed(config), state.engine.CodecWindow(), stream);
  GeneratedAudio result;
  result.sample_rate = moss::kSampleRate;
  moss::CopyMono(audio.pcm.data(), audio.pcm.size() / 2, result.samples);
  return result;
}

}  // namespace sherpa_onnx
