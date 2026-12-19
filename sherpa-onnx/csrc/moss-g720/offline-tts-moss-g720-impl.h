#pragma once

#include <memory>
#include <string>
#include "sherpa-onnx/csrc/offline-tts-impl.h"

namespace sherpa_onnx {

class OfflineTtsMossG720Impl final : public OfflineTtsImpl {
 public:
  explicit OfflineTtsMossG720Impl(const std::string& model_dir, int32_t num_threads);
  ~OfflineTtsMossG720Impl() override;
  std::vector<uint8_t> PrepareVoiceReference(const GenerationConfig&, bool) override;
  void LoadVoiceReference(const std::vector<uint8_t>&) override;

  GeneratedAudio Generate(const std::string& text, const GenerationConfig& config,
                          GeneratedAudioCallback callback = nullptr) const override;
  int32_t SampleRate() const override { return 48000; }

 private:
  struct Impl;
  std::unique_ptr<Impl> instance_;
};

}  // namespace sherpa_onnx


