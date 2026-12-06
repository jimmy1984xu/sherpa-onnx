// sherpa-onnx/csrc/offline-tts-model-config.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-tts-model-config.h"
#include "sherpa-onnx/csrc/matcha-neon/session.h"
#include "sherpa-onnx/csrc/neon-threads.h"
#include "sherpa-onnx/csrc/piper-neon/session.h"

#include <string>

#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

void OfflineTtsModelConfig::Register(ParseOptions *po) {
  vits.Register(po);
  matcha.Register(po);
  kokoro.Register(po);
  zipvoice.Register(po);
  kitten.Register(po);
  pocket.Register(po);
  supertonic.Register(po);

  po->Register("num-threads", &num_threads,
               "Number of threads to run the neural network");

  po->Register("debug", &debug,
               "true to print model information while loading it.");

  po->Register("provider", &provider,
               "Specify a provider: neon for TTS AOT, or cpu, cuda, coreml for ONNX.");
}

bool OfflineTtsModelConfig::UsesTtsAotPath() const {
  const auto uses_aot = [](const std::string &path) {
    return (path.size() >= 4 && path.compare(path.size() - 4, 4, ".aot") == 0) ||
           path.find(".aot/") != std::string::npos ||
           path.find(".aot\\") != std::string::npos;
  };
  return uses_aot(vits.model) || uses_aot(matcha.acoustic_model) || uses_aot(matcha.vocoder);
}

bool OfflineTtsModelConfig::Validate() const {
  if (UsesTtsAotPath() && provider != "neon") {
    SHERPA_ONNX_LOGE("TTS AOT requires provider=neon.");
    return false;
  }
  if (provider == "neon") {
#ifdef SHERPA_ONNX_ENABLE_MATCHA_NEON
    try {
      const bool piper = !vits.model.empty();
      if (piper == !matcha.acoustic_model.empty() || !matcha.vocoder.empty() ||
          !zipvoice.encoder.empty() || !zipvoice.decoder.empty() ||
          !kokoro.model.empty() || !kitten.model.empty() ||
          !pocket.lm_flow.empty() || !supertonic.tts_json.empty())
        throw std::invalid_argument("NEON TTS requires exactly one Matcha or Piper AOT");
      if (!neon::ValidNumThreads(num_threads))
        throw std::invalid_argument("NEON TTS num_threads must be 0–8");
      if (piper) {
        if (vits.noise_scale != .667f || vits.noise_scale_w != .8f || vits.length_scale != 1.f ||
            !vits.tokens.empty() || !vits.data_dir.empty() || !vits.lexicon.empty())
          throw std::invalid_argument("Piper NEON uses the AOT frontend and frozen scales");
        transai::piper_neon::Validate(vits.model);
      } else {
        if (matcha.noise_scale != .667f || matcha.length_scale != 1.f ||
            !matcha.tokens.empty() || !matcha.data_dir.empty() || !matcha.lexicon.empty())
          throw std::invalid_argument("Matcha NEON uses the AOT frontend and frozen scales");
        transai::matcha_neon::Validate(matcha.acoustic_model);
      }
      return true;
    } catch (const std::exception &e) {
      SHERPA_ONNX_LOGE("%s", e.what());
      return false;
    }
#else
    SHERPA_ONNX_LOGE("NEON TTS requires an Android arm64 build with NEON enabled.");
    return false;
#endif
  }
  if (num_threads < 1) {
    SHERPA_ONNX_LOGE("num_threads should be > 0. Given %d", num_threads);
    return false;
  }

  if (!vits.model.empty()) {
    return vits.Validate();
  }

  if (!matcha.acoustic_model.empty()) {
    return matcha.Validate();
  }

  if (!zipvoice.decoder.empty()) {
    return zipvoice.Validate();
  }

  if (!kokoro.model.empty()) {
    return kokoro.Validate();
  }

  if (!kitten.model.empty()) {
    return kitten.Validate();
  }

  if (!pocket.lm_flow.empty()) {
    return pocket.Validate();
  }

  if (!supertonic.tts_json.empty()) {
    return supertonic.Validate();
  }

  SHERPA_ONNX_LOGE("Please provide exactly one tts model.");

  return false;
}

std::string OfflineTtsModelConfig::ToString() const {
  std::ostringstream os;

  os << "OfflineTtsModelConfig(";
  os << "vits=" << vits.ToString() << ", ";
  os << "matcha=" << matcha.ToString() << ", ";
  os << "kokoro=" << kokoro.ToString() << ", ";
  os << "zipvoice=" << zipvoice.ToString() << ", ";
  os << "kitten=" << kitten.ToString() << ", ";
  os << "pocket=" << pocket.ToString() << ", ";
  os << "supertonic=" << supertonic.ToString() << ", ";
  os << "num_threads=" << num_threads << ", ";
  os << "debug=" << (debug ? "True" : "False") << ", ";
  os << "provider=\"" << provider << "\")";

  return os.str();
}

}  // namespace sherpa_onnx
