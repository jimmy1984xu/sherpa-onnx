#include "offline-tts-moss-impl.h"

#include "sherpa-onnx/csrc/moss-audio.h"
#include "sherpa-onnx/csrc/voice-reference.h"

namespace sherpa_onnx {

OfflineTtsMossImpl::OfflineTtsMossImpl(const std::string& model_dir, int num_threads)
    : engine_(model_dir, num_threads) {
  const auto status = tokenizer_.LoadFromSerializedProto(
      transai::aot::File::Open(model_dir)->Text("tokenizer/tokenizer.model"));
  moss::require(status.ok(), status.ToString());
}

void OfflineTtsMossImpl::PrepareLocked(const GenerationConfig& config) const {
  moss::require(config.reference_sample_rate > 0 && !config.reference_audio.empty() &&
                config.reference_audio.size() <= size_t(std::numeric_limits<int32_t>::max()),
                "MOSS voice cloning requires a mono reference and sample rate");
  if (prepared_ && reference_sample_rate_ == config.reference_sample_rate &&
      reference_audio_ == config.reference_audio) return;
  const auto stereo = moss::PlanarReference(config);
  auto prepared = engine_.prepareReference(stereo.data(), stereo.size() / 2);
  auto key = config.reference_audio;
  prepared_ = std::move(prepared);
  reference_audio_ = std::move(key);
  reference_sample_rate_ = config.reference_sample_rate;
}

std::vector<uint8_t> OfflineTtsMossImpl::PrepareVoiceReference(
    const GenerationConfig& config, bool export_vector) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!export_vector) {
    PrepareLocked(config);
    return {};
  }
  const auto stereo = moss::PlanarReference(config);
  const auto codes = engine_.encodeVoice(stereo.data(), stereo.size() / 2);
  return voice_reference::Pack(codes.data(), codes.size());
}

void OfflineTtsMossImpl::LoadVoiceReference(const std::vector<uint8_t>& payload) {
  const auto codes = voice_reference::Unpack<int32_t>(payload);
  moss::require(codes.size() <= 16 * 375, "MOSS voice reference exceeds 30 seconds");
  std::lock_guard<std::mutex> lock(mutex_);
  prepared_ = engine_.prepareReference(codes);
  reference_sample_rate_ = 0;
  reference_audio_.clear();
}

GeneratedAudio OfflineTtsMossImpl::Generate(const std::string& text, const GenerationConfig& config,
                                            GeneratedAudioCallback callback) const {
  const auto start = moss::Clock::now();
  moss::require(!text.empty(), "MOSS target text is required");
  std::lock_guard<std::mutex> lock(mutex_);

  std::vector<int> ids;
  const auto status = tokenizer_.Encode(text, &ids);
  moss::require(status.ok() && !ids.empty(), "MOSS could not tokenize target text");
  const auto chunks = moss::ChunkTokens(ids);

  moss::PcmCallback stream;
  std::vector<float> chunk;
  if (callback) {
    stream = [&](const float* pcm, size_t frames) {
      moss::CopyMono(pcm, frames, chunk);
      // Duration is only known after the autoregressive stop token.
      return callback(chunk.data(), static_cast<int32_t>(frames), 0.f) != 0;
    };
  }
  const std::vector<int32_t> pauses(chunks.size()-1, moss::kChunkPauseSamples);
  const auto seed = moss::Seed(config);
  const auto pcmWindow = engine_.codecWindow(text);
  if (!config.use_prepared_reference) PrepareLocked(config);
  moss::require(prepared_.has_value(), "Missing MOSS voice reference");
  const auto output = engine_.synthesizePrepared(*prepared_, chunks, pauses, seed, stream, start, pcmWindow);
  GeneratedAudio audio;
  audio.sample_rate = moss::kRate;
  moss::CopyMono(output.pcm.data(), output.pcm.size() / 2, audio.samples);
  return audio;
}

}  // namespace sherpa_onnx

