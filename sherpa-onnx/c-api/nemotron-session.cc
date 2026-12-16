#include "sherpa-onnx/c-api/c-api.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/nemotron-cpu/session.h"

#if defined(__ANDROID__) && defined(__aarch64__)
#include "sherpa-onnx/csrc/nemotron-neon/runtime.h"
#include "sherpa-onnx/c-api/neon-instance.h"
#endif

struct SherpaOnnxNemotronSession {
  std::unique_ptr<transai::nemotron::cpu::NemotronCpuRuntime> cpu;
#if defined(__ANDROID__) && defined(__aarch64__)
  std::unique_ptr<transai::nemotron::Runtime> neon;
  sherpa_onnx::neon::CpuAffinity affinity;
  std::vector<int16_t> pcm;
  std::string rttm;
#endif
};

namespace {
bool HasPath(const char* path) { return path && *path; }
}  // namespace

SherpaOnnxNemotronSession *SherpaOnnxCreateNemotronSessionCpu(
    const SherpaOnnxNemotronSessionCpuConfig *config) {
  if (!config || config->num_threads < 0 || !HasPath(config->embed_onnx) ||
      !HasPath(config->step_onnx) || !HasPath(config->mel_filters) ||
      !HasPath(config->silence_embeds)) return nullptr;
  try {
    auto session = std::make_unique<SherpaOnnxNemotronSession>();
    transai::nemotron::cpu::SessionConfig opts{
        config->embed_onnx, config->step_onnx, config->mel_filters,
        config->silence_embeds, config->num_threads};
    session->cpu = std::make_unique<transai::nemotron::cpu::NemotronCpuRuntime>(opts);
    return session.release();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s: %s\n", __func__, e.what());
    return nullptr;
  }
}

SherpaOnnxNemotronSession *SherpaOnnxCreateNemotronSessionNeon(
    const SherpaOnnxNemotronDiarizationConfig *config, const SherpaOnnxNeonCpuConfig *cpu) {
#if defined(__ANDROID__) && defined(__aarch64__)
  return sherpa_onnx::neon::CreateNeonInstance(
      config, cpu, __func__, [&](int32_t threads) {
        auto handle = std::make_unique<SherpaOnnxNemotronSession>();
        handle->neon = std::make_unique<transai::nemotron::Runtime>(config->model, threads);
        return handle;
      });
#else
  return nullptr;
#endif
}

void SherpaOnnxDestroyNemotronSession(const SherpaOnnxNemotronSession *session) {
  delete session;
}

void SherpaOnnxNemotronSessionResetContinuity(SherpaOnnxNemotronSession *session) {
  if (!session) return;
#if defined(__ANDROID__) && defined(__aarch64__)
  if (session->neon) {
    session->neon->ResetContinuity();
    session->rttm.clear();
    return;
  }
#endif
  session->cpu->ResetContinuity();
}

int32_t SherpaOnnxNemotronSessionAcceptWaveform(
    SherpaOnnxNemotronSession *session, const float *samples, int32_t n,
    int64_t offset, SherpaOnnxNemotronSessionResult *out) {
  if (!out) return -1;
  *out = {};
  if (!session || !samples || n <= 0 || n > SHERPA_ONNX_NEMOTRON_MAX_SAMPLES ||
      offset < 0 || offset > std::numeric_limits<int64_t>::max() - n) return -1;
  if (n < 160) return 0;
  if (!std::all_of(samples, samples + n, [](float f) { return std::isfinite(f); }))
    return -1;
  try {
#if defined(__ANDROID__) && defined(__aarch64__)
    if (session->neon) {
      const sherpa_onnx::neon::ScopedInferenceCore placement(session->affinity);
      session->pcm.resize(n);
      std::transform(samples, samples + n, session->pcm.begin(), [](float f) {
        const float v = std::clamp(f, -1.f, 32767.f / 32768.f);
        return static_cast<int16_t>(std::lround(v * 32768.f));
      });
      transai::nemotron::NeonTimelineView view;
      if (!session->neon->AcceptWaveform(session->pcm.data(), n, offset, &view)) return -1;
      session->rttm = view.rttm;
      *out = {offset, n / 160, 8, nullptr, session->rttm.c_str()};
      return 1;
    }
#endif
    transai::nemotron::cpu::TimelineView view;
    if (!session->cpu->AcceptWaveform(samples, n, offset, &view)) return -1;
    if (view.frame_count == 0) return 0;
    *out = {offset, view.frame_count, view.num_speakers, view.timeline, nullptr};
    return 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s: %s\n", __func__, e.what());
    return -1;
  }
}
