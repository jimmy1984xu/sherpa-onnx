#ifndef SHERPA_ONNX_C_API_NEON_INSTANCE_H_
#define SHERPA_ONNX_C_API_NEON_INSTANCE_H_

#include <cstdio>
#include <cstring>
#include <exception>

#include "sherpa-onnx/c-api/c-api.h"
#include "sherpa-onnx/csrc/neon-cpu-affinity.h"

namespace sherpa_onnx::neon {

template <typename Config, typename Factory>
auto CreateNeonInstance(const Config *config, const SherpaOnnxNeonCpuConfig *cpu,
                        const char *method, Factory factory)
    -> decltype(factory(0).release()) {
  if (!config || !config->model || !*config->model || !config->provider ||
      std::strcmp(config->provider, "neon") != 0) {
    return nullptr;
  }
  if (!ValidNumThreads(config->num_threads)) {
    std::fprintf(stderr, "%s: num_threads must be in [0, 8]\n", method);
    return nullptr;
  }
  try {
    const auto threads = ResolveNumThreads(config->num_threads);
    auto affinity = cpu ? CpuAffinity::Resolve(cpu->cpu_cores, cpu->num_cpu_cores,
                                               threads)
                        : CpuAffinity{};
    ScopedCpuAffinityRequest placement(affinity);
    auto handle = factory(threads);
    placement.ApplyWorkers();
    handle->affinity = affinity;
    return handle.release();
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s: %s\n", method, e.what());
    return nullptr;
  }
}

}  // namespace sherpa_onnx::neon

#endif  // SHERPA_ONNX_C_API_NEON_INSTANCE_H_
