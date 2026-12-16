#pragma once

#include <mutex>

#include "sherpa-onnx/csrc/moss-neon/mapped-ort-graph.h"
#include "sentencepiece_processor.h"
#include "sherpa-onnx/csrc/offline-tts-impl.h"

namespace sherpa_onnx {

class OfflineTtsPocketNeonImpl final : public OfflineTtsImpl {
 public:
  OfflineTtsPocketNeonImpl(const std::string& model, const std::string& language, int num_threads);

  int32_t SampleRate() const override { return 24000; }
  double PrepareReference(const GenerationConfig& config) const;
  std::vector<uint8_t> PrepareVoiceReference(const GenerationConfig&, bool) override;
  void LoadVoiceReference(const std::vector<uint8_t>&) override;
  GeneratedAudio Generate(const std::string& text, const GenerationConfig& config,
                          GeneratedAudioCallback callback = nullptr) const override;

 private:
  void PrepareLocked(const GenerationConfig& config) const;
  MossOrt::Value EncodeReference(const GenerationConfig& config) const;
  void SetPrefix(MossOrt::Value encoded) const;
  using State = moss::TensorMap;
  static State Initialize(const moss::json& state_spec);
  State RunMain(MossOrt::Value sequence, MossOrt::Value embedding, State& state) const;

  moss::json bundle_;
  MossOrt::Env env_;
  mutable moss::Graph encoder_, text_, main_, flow_, decoder_;
  sentencepiece::SentencePieceProcessor tokenizer_;
  mutable std::mutex mutex_;
  mutable State prefix_;
  mutable std::vector<float> reference_;
  mutable int32_t reference_rate_ = 0;
};

}  // namespace sherpa_onnx
