#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/offline-tts.h"
#include "sherpa-onnx/csrc/resample.h"

namespace sherpa_onnx::moss {

inline constexpr int32_t kSampleRate = 48000;
inline constexpr size_t kTextChunkTokens = 75;
inline constexpr int32_t kChunkPauseSamples = kSampleRate / 5;

inline uint32_t Seed(const GenerationConfig& config, uint32_t default_seed = 20261124) {
  const auto it = config.extra.find("seed");
  if (it == config.extra.end()) return default_seed;
  size_t parsed = 0;
  const auto value = std::stoull(it->second, &parsed);
  if (parsed != it->second.size() || value > UINT32_MAX)
    throw std::invalid_argument("Invalid TTS sampling seed");
  return static_cast<uint32_t>(value);
}

inline std::vector<float> PlanarReference(const GenerationConfig& config) {
  if (config.reference_sample_rate <= 0 || config.reference_audio.empty() ||
      config.reference_audio.size() > size_t(std::numeric_limits<int32_t>::max()) ||
      !std::all_of(config.reference_audio.begin(), config.reference_audio.end(),
                   [](float value) { return std::isfinite(value); })) {
    throw std::invalid_argument("MOSS requires finite mono reference PCM and its sample rate");
  }
  const auto* mono = &config.reference_audio;
  std::vector<float> resampled;
  if (config.reference_sample_rate != kSampleRate) {
    const float cutoff = 0.99f * 0.5f * std::min(config.reference_sample_rate, kSampleRate);
    LinearResample resample(config.reference_sample_rate, kSampleRate, cutoff, 6);
    resample.Resample(mono->data(), mono->size(), true, &resampled);
    mono = &resampled;
  }
  if (mono->empty() || mono->size() > size_t(std::numeric_limits<int32_t>::max()))
    throw std::invalid_argument("Invalid MOSS resampled reference length");
  std::vector<float> planar;
  planar.reserve(mono->size() * 2);
  planar.insert(planar.end(), mono->begin(), mono->end());
  planar.insert(planar.end(), mono->begin(), mono->end());
  return planar;
}

inline void CopyMono(const float* stereo, size_t frames, std::vector<float>& mono) {
  mono.resize(frames);
  for (size_t i = 0; i < frames; ++i)
    mono[i] = 0.5f * (stereo[2 * i] + stereo[2 * i + 1]);
}

inline std::vector<std::vector<int32_t>> ChunkTokens(const std::vector<int>& ids) {
  std::vector<std::vector<int32_t>> chunks;
  for (size_t first = 0; first < ids.size(); first += kTextChunkTokens) {
    const auto end = std::min(first + kTextChunkTokens, ids.size());
    chunks.emplace_back(ids.begin() + first, ids.begin() + end);
  }
  return chunks;
}
}  // namespace sherpa_onnx::moss
