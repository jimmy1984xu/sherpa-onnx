#include "sherpa-onnx/csrc/pocket-tts-aot.h"

#include "sherpa-onnx/csrc/pocket-neon/offline-tts-pocket-neon.h"
#ifdef SHERPA_ONNX_ENABLE_MOSS_G720
#include "sherpa-onnx/csrc/pocket-g720/pocket-g720.h"
#endif

namespace sherpa_onnx {

std::string PocketAotProvider(const std::string& model) {
  const auto file = transai::aot::File::Open(model);
  const auto& manifest = file->manifest();
  if (manifest.at("architecture").at("family") != "pocket-tts")
    throw std::invalid_argument("Expected a Pocket voice cloning AOT");
  return manifest.at("aot").at("provider").get<std::string>();
}

std::unique_ptr<OfflineTts> CreatePocketAotTts(const std::string& model,
    const std::string& provider, const std::string& language, int num_threads) {
  if (provider == "neon")
    return std::make_unique<OfflineTts>(
        std::make_unique<OfflineTtsPocketNeonImpl>(model, language, num_threads));
#ifdef SHERPA_ONNX_ENABLE_MOSS_G720
  if (provider == "MaliG720")
    return std::make_unique<OfflineTts>(CreatePocketG720Resident(model, language));
#endif
  throw std::invalid_argument("Pocket AOT provider is unavailable");
}

}  // namespace sherpa_onnx
