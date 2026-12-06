#include "sherpa-onnx/csrc/moss-tts-aot.h"

#include <stdexcept>

#include "sherpa-onnx/csrc/moss-neon/offline-tts-moss-impl.h"
#ifdef SHERPA_ONNX_ENABLE_MOSS_G720
#include "sherpa-onnx/csrc/moss-g720/offline-tts-moss-g720-impl.h"
#endif

namespace sherpa_onnx {

std::string MossAotProvider(const std::string& model) {
  const auto file = transai::aot::File::Open(model);
  const auto& manifest = file->manifest();
  if (manifest.at("architecture").at("family") != "moss-tts-nano")
    throw std::invalid_argument("Expected a MOSS voice cloning AOT");
  return manifest.at("aot").at("provider").get<std::string>();
}

std::unique_ptr<OfflineTts> CreateMossAotTts(
    const std::string& model, const std::string& provider, int num_threads) {
  if (provider == "neon")
    return std::make_unique<OfflineTts>(std::make_unique<OfflineTtsMossImpl>(
        model, num_threads));
#ifdef SHERPA_ONNX_ENABLE_MOSS_G720
  if (provider == "MaliG720")
    return std::make_unique<OfflineTts>(
        std::make_unique<OfflineTtsMossG720Impl>(model, num_threads));
#endif
  throw std::invalid_argument("MOSS AOT provider is unavailable");
}
}
