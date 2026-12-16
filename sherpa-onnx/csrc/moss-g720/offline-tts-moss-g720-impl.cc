#include "offline-tts-moss-g720-impl.h"
#include "sentencepiece_processor.h"

#include "moss_g720.h"
#include "sherpa-onnx/csrc/moss-audio.h"
#include "sherpa-onnx/csrc/voice-reference.h"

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

  void Prepare(const GenerationConfig& config, std::vector<int32_t>* codes = nullptr) {
    if (config.reference_sample_rate <= 0 || config.reference_audio.empty() ||
        config.reference_audio.size() > uint64_t(config.reference_sample_rate) * 16)
      throw std::invalid_argument("MOSS GPU requires a reference of up to 16 seconds");
    if (!codes && reference_sample_rate == config.reference_sample_rate && reference == config.reference_audio)
      return;
    reference_sample_rate = 0;
    auto stereo = moss::PlanarReference(config);
    engine.PrepareReference(stereo.data(), stereo.size() / 2, codes);
    reference = config.reference_audio;
    reference_sample_rate = config.reference_sample_rate;
  }
};

OfflineTtsMossG720Impl::OfflineTtsMossG720Impl(const std::string& model_dir, int32_t /*num_threads*/)
    : instance_(std::make_unique<Impl>(model_dir)) {}
OfflineTtsMossG720Impl::~OfflineTtsMossG720Impl() = default;

std::vector<uint8_t> OfflineTtsMossG720Impl::PrepareVoiceReference(
    const GenerationConfig& config, bool export_vector) {
  auto& state = *instance_;
  std::lock_guard<std::mutex> guard(state.lock);
  std::vector<int32_t> codes;
  state.Prepare(config, export_vector ? &codes : nullptr);
  return export_vector ? voice_reference::Pack(codes.data(), codes.size()) : std::vector<uint8_t>{};
}

void OfflineTtsMossG720Impl::LoadVoiceReference(const std::vector<uint8_t>& payload) {
  auto& state = *instance_;
  std::lock_guard<std::mutex> guard(state.lock);
  state.engine.LoadReference(voice_reference::Unpack<int32_t>(payload));
  state.reference.clear();
  state.reference_sample_rate = 0;
}

GeneratedAudio OfflineTtsMossG720Impl::Generate(
    const std::string& text, const GenerationConfig& config, GeneratedAudioCallback callback) const {
  auto& state = *instance_;
  std::lock_guard<std::mutex> guard(state.lock);
  if (text.empty()) throw std::invalid_argument("MOSS target text is required");
  std::vector<int> ids;
  const auto tokenization = state.tokenizer.Encode(text, &ids);
  if (!tokenization.ok() || ids.empty()) throw std::invalid_argument("MOSS could not tokenize the text");
  auto chunks = moss::ChunkTokens(ids);

  if (!config.use_prepared_reference) state.Prepare(config);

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
