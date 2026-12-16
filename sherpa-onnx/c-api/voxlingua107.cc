#include "sherpa-onnx/c-api/c-api.h"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <string>

#include "sherpa-onnx/csrc/voxlingua107-cpu/runtime.h"

#if defined(__ANDROID__) && defined(__aarch64__)
#include "sherpa-onnx/c-api/neon-instance.h"
#include "sherpa-onnx/csrc/voxlingua107-neon/runtime.h"
#endif

struct SherpaOnnxVoxLingua107 {
  std::unique_ptr<transai::voxlingua107::cpu::Runtime> cpu;
#if defined(__ANDROID__) && defined(__aarch64__)
  std::unique_ptr<transai::voxlingua107::Runtime> neon;
  sherpa_onnx::neon::CpuAffinity affinity;
#endif
};

namespace {
struct Result : SherpaOnnxVoxLingua107Result {
  std::string label;
};

template <class Output>
const SherpaOnnxVoxLingua107Result *MakeResult(Output output) {
  auto result = std::make_unique<Result>();
  result->language_id = static_cast<int32_t>(output.language_id);
  result->label = std::move(output.language);
  result->language = result->label.c_str();
  result->probability = output.probability;
  std::copy(output.log_probabilities.begin(), output.log_probabilities.end(), result->log_probabilities);
  std::copy(output.embedding.begin(), output.embedding.end(), result->embedding);
  return result.release();
}
}  // namespace

const SherpaOnnxVoxLingua107 *SherpaOnnxCreateVoxLingua107Cpu(
    const SherpaOnnxVoxLingua107CpuConfig *config) {
  if (!config || !config->model || !*config->model || !config->lang_map ||
      !*config->lang_map || config->num_threads < 0) return nullptr;
  try {
    auto result = std::make_unique<SherpaOnnxVoxLingua107>();
    result->cpu = std::make_unique<transai::voxlingua107::cpu::Runtime>(
        config->model, config->lang_map, config->num_threads);
    return result.release();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s: %s\n", __func__, e.what());
    return nullptr;
  }
}

const SherpaOnnxVoxLingua107 *SherpaOnnxCreateVoxLingua107WithCpuConfig(
    const SherpaOnnxVoxLingua107Config *config, const SherpaOnnxNeonCpuConfig *cpu) {
#if defined(__ANDROID__) && defined(__aarch64__)
  return sherpa_onnx::neon::CreateNeonInstance(
      config, cpu, __func__, [&](int32_t threads) {
        auto handle = std::make_unique<SherpaOnnxVoxLingua107>();
        handle->neon = std::make_unique<transai::voxlingua107::Runtime>(config->model, threads);
        return handle;
      });
#else
  return nullptr;
#endif
}

void SherpaOnnxDestroyVoxLingua107(const SherpaOnnxVoxLingua107 *identifier) {
  delete identifier;
}

const SherpaOnnxVoxLingua107Result *SherpaOnnxVoxLingua107Compute(
    const SherpaOnnxVoxLingua107 *identifier, const float *samples, int32_t n) {
  if (!identifier || !samples || n <= 0) return nullptr;
  try {
#if defined(__ANDROID__) && defined(__aarch64__)
    if (identifier->neon) {
      const sherpa_onnx::neon::ScopedInferenceCore affinity(identifier->affinity);
      return MakeResult(identifier->neon->Process(samples, n));
    }
#endif
    return MakeResult(identifier->cpu->Process(samples, n));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s: %s\n", __func__, e.what());
    return nullptr;
  }
}

void SherpaOnnxDestroyVoxLingua107Result(const SherpaOnnxVoxLingua107Result *result) {
  delete static_cast<const Result *>(result);
}
