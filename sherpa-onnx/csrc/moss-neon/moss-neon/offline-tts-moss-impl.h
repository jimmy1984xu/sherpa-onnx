#pragma once

#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "moss_model.h"
#include "sentencepiece_processor.h"
#include "sherpa-onnx/csrc/offline-tts-impl.h"

namespace sherpa_onnx {

class OfflineTtsMossImpl final : public OfflineTtsImpl {
 public:
  explicit OfflineTtsMossImpl(const std::string& model_dir, int num_threads);
  std::vector<uint8_t> PrepareVoiceReference(const GenerationConfig&, bool) override;
  void LoadVoiceReference(const std::vector<uint8_t>&) override;

  GeneratedAudio Generate(const std::string& text, const GenerationConfig& config,
                          GeneratedAudioCallback callback = nullptr) const override;
  int32_t SampleRate() const override { return moss::kRate; }

 private:
  void PrepareLocked(const GenerationConfig& config) const;
  sentencepiece::SentencePieceProcessor tokenizer_;
  mutable std::mutex mutex_;
  mutable moss::Moss engine_;
  mutable std::optional<moss::PreparedReference> prepared_;
  mutable std::vector<float> reference_audio_;
  mutable int32_t reference_sample_rate_ = 0;
};

}  // namespace sherpa_onnx

