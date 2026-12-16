#ifndef SHERPA_ONNX_CSRC_NEMOTRON_CONTINUITY_H_
#define SHERPA_ONNX_CSRC_NEMOTRON_CONTINUITY_H_

#include <cstdint>

namespace transai::nemotron {

// Negative means the new segment starts a fresh cache.
inline int ContinuitySilenceFrames(int64_t offset, int64_t previous_end,
                                  int samples_per_embedding) {
  if (previous_end < 0) return 0;
  const int64_t gap = offset - previous_end;
  if (gap < 0 || gap > 3 * 16000) return -1;
  return (gap + samples_per_embedding - 1) / samples_per_embedding;
}

}  // namespace transai::nemotron

#endif  // SHERPA_ONNX_CSRC_NEMOTRON_CONTINUITY_H_
