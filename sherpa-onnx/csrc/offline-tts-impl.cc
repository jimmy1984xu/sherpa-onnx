// sherpa-onnx/csrc/offline-tts-impl.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-tts-impl.h"
#include "sherpa-onnx/csrc/matcha-neon/session.h"
#ifdef SHERPA_ONNX_ENABLE_MATCHA_NEON
#include "sherpa-onnx/csrc/piper-neon/session.h"
#include "sherpa-onnx/csrc/piper-neon/impl.h"
#endif

#include <memory>
#include <vector>

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#include "android/asset_manager_jni.h"
#endif

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

#include "sherpa-onnx/csrc/offline-tts-kitten-impl.h"
#include "sherpa-onnx/csrc/offline-tts-kokoro-impl.h"
#include "sherpa-onnx/csrc/offline-tts-matcha-impl.h"
#include "sherpa-onnx/csrc/offline-tts-pocket-impl.h"
#include "sherpa-onnx/csrc/offline-tts-supertonic-impl.h"
#include "sherpa-onnx/csrc/offline-tts-vits-impl.h"
#include "sherpa-onnx/csrc/offline-tts-zipvoice-impl.h"

namespace sherpa_onnx {

std::vector<int64_t> OfflineTtsImpl::AddBlank(const std::vector<int64_t> &x,
                                              int32_t blank_id /*= 0*/) const {
  // we assume the blank ID is 0
  std::vector<int64_t> buffer(x.size() * 2 + 1, blank_id);
  int32_t i = 1;
  for (auto k : x) {
    buffer[i] = k;
    i += 2;
  }
  return buffer;
}

std::unique_ptr<OfflineTtsImpl> OfflineTtsImpl::Create(
    const OfflineTtsConfig &config) {
  if (config.model.UsesTtsAotPath() && config.model.provider != "neon")
    throw std::invalid_argument("TTS AOT requires provider=neon.");
#ifdef SHERPA_ONNX_ENABLE_MATCHA_NEON
  if (config.model.provider == "neon" && !config.Validate())
    throw std::invalid_argument("Invalid NEON TTS AOT configuration.");
  if (config.model.provider == "neon" && !config.model.vits.model.empty()) {
    const auto path=config.model.vits.model;
    auto mapped=config;const auto frontend=transai::tts_neon::Frontend(path,false);
    std::future<std::string> ready;
    if(!std::filesystem::is_regular_file(frontend+"/.ready"))ready=std::async(std::launch::async,[path]{return transai::tts_neon::Frontend(path);});
    mapped.model.vits.model=path+"/tts/encoder.ort";
    mapped.model.vits.tokens=frontend+"/tokens.txt";
    mapped.model.vits.data_dir=frontend+"/espeak-ng-data";
    const bool bryce=transai::aot::File::Open(path)->manifest().at("architecture").at("family")=="piper-en-bryce-tts";
    return std::make_unique<PiperNeonImpl>(mapped,std::move(ready),bryce);
  }
  if(config.model.provider=="neon") {
    auto mapped=config;
    const auto path=config.model.matcha.acoustic_model;
    const auto frontend=transai::tts_neon::Frontend(path,false);
    std::future<std::string> ready;
    if(!std::filesystem::is_regular_file(frontend+"/.ready"))
      ready=std::async(std::launch::async,[path]{
        transai::matcha_neon::LoadProfile profile("frontend-cache");
        return transai::tts_neon::Frontend(path);
      });
    mapped.model.matcha.lexicon=frontend+"/lexicon.bin";
    mapped.model.matcha.tokens=frontend+"/tokens.txt";
    mapped.model.matcha.data_dir=frontend+"/espeak-ng-data";
    mapped.rule_fsts=frontend+"/phone-zh.fst,"+frontend+"/date-zh.fst,"+frontend+"/number-zh.fst";
    mapped.model.matcha.acoustic_model += "/tts/acoustic.ort";
    mapped.model.matcha.vocoder=config.model.matcha.acoustic_model+"/tts/vocoder.ort";
    return std::make_unique<OfflineTtsMatchaImpl>(mapped,std::move(ready));
  }
#else
  if (config.model.provider == "neon")
    throw std::invalid_argument("NEON TTS is unavailable in this build.");
#endif
  if (!config.model.vits.model.empty()) {
    return std::make_unique<OfflineTtsVitsImpl>(config);
  } else if (!config.model.matcha.acoustic_model.empty()) {
    return std::make_unique<OfflineTtsMatchaImpl>(config);
  } else if (!config.model.zipvoice.encoder.empty() &&
             !config.model.zipvoice.decoder.empty()) {
    return std::make_unique<OfflineTtsZipvoiceImpl>(config);
  } else if (!config.model.kokoro.model.empty()) {
    return std::make_unique<OfflineTtsKokoroImpl>(config);
  } else if (!config.model.kitten.model.empty()) {
    return std::make_unique<OfflineTtsKittenImpl>(config);
  } else if (!config.model.pocket.lm_flow.empty()) {
    return std::make_unique<OfflineTtsPocketImpl>(config);
  } else if (!config.model.supertonic.tts_json.empty()) {
    return std::make_unique<OfflineTtsSupertonicImpl>(config);
  }

  SHERPA_ONNX_LOGE("Please provide a tts model.");

  return {};
}

template <typename Manager>
std::unique_ptr<OfflineTtsImpl> OfflineTtsImpl::Create(
    Manager *mgr, const OfflineTtsConfig &config) {
  if (config.model.provider == "neon" || config.model.UsesTtsAotPath())
    return Create(config);  // NEON AOT is one filesystem file.
  if (!config.model.vits.model.empty()) {
    return std::make_unique<OfflineTtsVitsImpl>(mgr, config);
  } else if (!config.model.matcha.acoustic_model.empty()) {
    return std::make_unique<OfflineTtsMatchaImpl>(mgr, config);
  } else if (!config.model.zipvoice.encoder.empty() &&
             !config.model.zipvoice.decoder.empty()) {
    return std::make_unique<OfflineTtsZipvoiceImpl>(mgr, config);
  } else if (!config.model.kokoro.model.empty()) {
    return std::make_unique<OfflineTtsKokoroImpl>(mgr, config);
  } else if (!config.model.kitten.model.empty()) {
    return std::make_unique<OfflineTtsKittenImpl>(mgr, config);
  } else if (!config.model.pocket.lm_flow.empty()) {
    return std::make_unique<OfflineTtsPocketImpl>(mgr, config);
  } else if (!config.model.supertonic.tts_json.empty()) {
    return std::make_unique<OfflineTtsSupertonicImpl>(mgr, config);
  }

  SHERPA_ONNX_LOGE("Please provide a tts model.");
  return {};
}

#if __ANDROID_API__ >= 9
template std::unique_ptr<OfflineTtsImpl> OfflineTtsImpl::Create(
    AAssetManager *mgr, const OfflineTtsConfig &config);
#endif

#if __OHOS__
template std::unique_ptr<OfflineTtsImpl> OfflineTtsImpl::Create(
    NativeResourceManager *mgr, const OfflineTtsConfig &config);
#endif

}  // namespace sherpa_onnx
