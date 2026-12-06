#ifndef SHERPA_ONNX_CSRC_NEON_ORT_SESSION_H_
#define SHERPA_ONNX_CSRC_NEON_ORT_SESSION_H_

#include <stdexcept>
#include <string>

#include "onnxruntime_c_api.h"
#include "sherpa-onnx/csrc/mali-g720/aot-file.h"
#include "sherpa-onnx/csrc/neon-cpu-affinity.h"

namespace transai::aot {

inline void RequireMappedOrtGraph(
    const File& file, const char* version = OrtGetApiBase()->GetVersionString()) {
  const auto& aot = file.manifest().at("aot");
  const auto format = aot.at("graph_format").get<std::string>();
  if (format != "ort" || aot.at("ort_runtime") != version)
    throw std::runtime_error("Unsupported NEON AOT graph format or ORT runtime");
}

// The mapping must outlive every session using these read-only bytes.
template <typename SessionOptions>
inline void SetMappedOrtGraphOptions(SessionOptions& options) {
  sherpa_onnx::neon::ScopedCpuAffinityRequest::ConfigureWorkers(options);
  options.SetGraphOptimizationLevel(ORT_DISABLE_ALL)
      .AddConfigEntry("session.load_model_format", "ORT")
      .AddConfigEntry("session.use_ort_model_bytes_directly", "1")
      .AddConfigEntry("session.use_ort_model_bytes_for_initializers", "1");
}

}  // namespace transai::aot
#endif
