#include "moss-ort.h"

namespace Ort = MossOrt;

#include <arm_neon.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "pack/kai_lhs_quant_pack_qai8dxp_f32.h"
#include "pack/kai_rhs_pack_nxk_qsi8cxp_qsi8cx_neon.h"
#include "matmul_clamp_f32_qai8dxp_qsi8cxp/kai_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm.h"

namespace {
template<class F>
OrtStatusPtr Guard(F&& f) noexcept {
  try {
    f();
    return nullptr;
  } catch (const Ort::Exception& error) {
    return Ort::GetApi().CreateStatus(error.GetOrtErrorCode(), error.what());
  } catch (const std::exception& error) {
    return Ort::GetApi().CreateStatus(ORT_FAIL, error.what());
  }
}

template<class F>
void Parallel(const Ort::KernelContext& ctx, size_t tasks, F fn) {
  if (tasks == 1) {
    fn(0);
    return;
  }
  ctx.ParallelFor([](void* p, size_t i) { (*static_cast<F*>(p))(i); },
                  tasks, 0, &fn);
}

float QuantizeVector(const float* input, size_t k, int8_t* output) {
  auto max = vdupq_n_f32(0);
  size_t i = 0;
  for (; i + 4 <= k; i += 4) {
    max = vmaxq_f32(max, vabsq_f32(vld1q_f32(input + i)));
  }
  float magnitude = vmaxvq_f32(max);
  for (; i < k; ++i) magnitude = std::max(magnitude, std::abs(input[i]));
  const float scale = magnitude > 0 ? magnitude / 127.f : 1.f;
  const auto inv = vdupq_n_f32(1.f / scale);
  i = 0;
  for (; i + 16 <= k; i += 16) {
    const auto a = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(input + i), inv));
    const auto b = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(input + i + 4), inv));
    const auto c = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(input + i + 8), inv));
    const auto d = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(input + i + 12), inv));
    const auto low = vcombine_s16(vqmovn_s32(a), vqmovn_s32(b));
    const auto high = vcombine_s16(vqmovn_s32(c), vqmovn_s32(d));
    vst1q_s8(output + i, vcombine_s8(vqmovn_s16(low), vqmovn_s16(high)));
  }
  for (; i < k; ++i) {
    output[i] = std::clamp<int>(std::nearbyint(input[i] / scale), -127, 127);
  }
  return scale;
}

int32_t Dot(const int8_t* input, const int8_t* weight, size_t k) {
  auto a = vdupq_n_s32(0), b = a, c = a, d = a;
  size_t i = 0;
  for (; i + 64 <= k; i += 64) {
    a = vdotq_s32(a, vld1q_s8(input + i), vld1q_s8(weight + i));
    b = vdotq_s32(b, vld1q_s8(input + i + 16), vld1q_s8(weight + i + 16));
    c = vdotq_s32(c, vld1q_s8(input + i + 32), vld1q_s8(weight + i + 32));
    d = vdotq_s32(d, vld1q_s8(input + i + 48), vld1q_s8(weight + i + 48));
  }
  a = vaddq_s32(vaddq_s32(a, b), vaddq_s32(c, d));
  for (; i + 16 <= k; i += 16) {
    a = vdotq_s32(a, vld1q_s8(input + i), vld1q_s8(weight + i));
  }
  int32_t sum = vaddvq_s32(a);
  for (; i < k; ++i) sum += int32_t(input[i]) * int32_t(weight[i]);
  return sum;
}

void DotFour(const int8_t* input, const int8_t* weight, size_t k, int32_t* output) {
  auto a0 = vdupq_n_s32(0), a1 = a0, b0 = a0, b1 = a0;
  auto c0 = a0, c1 = a0, d0 = a0, d1 = a0;
  for (size_t i = 0; i < k; i += 32) {
    const auto x0 = vld1q_s8(input + i);
    const auto x1 = vld1q_s8(input + i + 16);
    a0 = vdotq_s32(a0, x0, vld1q_s8(weight + i));
    a1 = vdotq_s32(a1, x1, vld1q_s8(weight + i + 16));
    b0 = vdotq_s32(b0, x0, vld1q_s8(weight + k + i));
    b1 = vdotq_s32(b1, x1, vld1q_s8(weight + k + i + 16));
    c0 = vdotq_s32(c0, x0, vld1q_s8(weight + 2*k + i));
    c1 = vdotq_s32(c1, x1, vld1q_s8(weight + 2*k + i + 16));
    d0 = vdotq_s32(d0, x0, vld1q_s8(weight + 3*k + i));
    d1 = vdotq_s32(d1, x1, vld1q_s8(weight + 3*k + i + 16));
  }
  output[0] = vaddvq_s32(vaddq_s32(a0, a1));
  output[1] = vaddvq_s32(vaddq_s32(b0, b1));
  output[2] = vaddvq_s32(vaddq_s32(c0, c1));
  output[3] = vaddvq_s32(vaddq_s32(d0, d1));
}

class W8Linear {
 public:
  explicit W8Linear(const OrtKernelInfo* raw, bool memoize = false) {
    const Ort::ConstKernelInfo info{raw};
    int constant = 0;
    const auto weight = info.GetTensorConstantInput(1, &constant);
    if (!constant) throw std::invalid_argument("W8Linear requires constant weight");
    const auto shape = weight.GetTensorTypeAndShapeInfo().GetShape();
    if (shape.size() != 2 || shape[0] < 1 || shape[1] < 1 || shape[1] > 32768) {
      throw std::invalid_argument("W8Linear expects a bounded [N,K] weight");
    }
    n_ = shape[0];
    k_ = shape[1];
    const auto scales = info.GetTensorConstantInput(2, &constant);
    if (!constant || scales.GetTensorTypeAndShapeInfo().GetElementCount() != n_) {
      throw std::invalid_argument("W8Linear expects N weight scales");
    }
    dot_four_ = k_ % 32 == 0;
    split_columns_ = true;
    if (memoize) {
      const auto vocab = info.GetAttribute<int64_t>("vocab");
      if (vocab < 1 || vocab > 65536) throw std::invalid_argument("Invalid memoized vocabulary");
      projections_.resize(vocab);
    }
  }

  OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
    return Guard([&] {
      const Ort::KernelContext ctx(raw);
      const auto input = ctx.GetInput(0);
      const auto info = input.GetTensorTypeAndShapeInfo();
      auto shape = info.GetShape();
      if (shape.empty() || size_t(shape.back()) != k_) {
        throw std::invalid_argument("W8Linear last input dimension differs from K");
      }
      const size_t rows = info.GetElementCount() / k_;
      shape.back() = n_;
      auto out = ctx.GetOutput(0, shape);
      if (!rows) return;
      const auto* x = input.GetTensorData<float>();
      const auto* w = ctx.GetInput(1).GetTensorData<int8_t>();
      const auto* scales = ctx.GetInput(2).GetTensorData<float>();
      auto* y = out.GetTensorMutableData<float>();
      if (!projections_.empty()) {
        const auto index = ctx.GetInput(3);
        if (rows != 1 || index.GetTensorTypeAndShapeInfo().GetElementCount() != 1) {
          throw std::invalid_argument("MemoW8Linear expects a single embedding index");
        }
        const auto token = index.GetTensorData<int64_t>()[0];
        if (token < 0 || size_t(token) >= projections_.size()) {
          throw std::invalid_argument("Embedding index out of range");
        }
        std::lock_guard<std::mutex> lock(projection_mutex_);
        auto& projection = projections_[token];
        if (!projection) {
          Project(ctx, x, w, scales, y);
          projection = std::make_unique<float[]>(n_);
          std::copy_n(y, n_, projection.get());
        } else {
          std::copy_n(projection.get(), n_, y);
        }
        return;
      }
      if (rows == 1) {
        Project(ctx, x, w, scales, y);
        return;
      }

      std::call_once(pack_once_, [&] {
        packed_.resize(kai_get_rhs_packed_size_rhs_pack_nxk_qsi8cxp_qsi8cx_neon(n_, k_, 4, 8, 1));
        const std::vector<float> bias(n_, 0.f);
        const kai_rhs_pack_qsi8cx_params params{1, 1.f};
        kai_run_rhs_pack_nxk_qsi8cxp_qsi8cx_neon(
            1, n_, k_, 4, 8, 1, w, bias.data(), scales, packed_.data(), 0, &params);
      });
      constexpr size_t tile = 16;
      const size_t row_tiles = (rows + tile - 1) / tile;
      const size_t parts = split_columns_ && n_ >= 128 && row_tiles < 4 ? 4 / row_tiles : 1;
      Parallel(ctx, row_tiles * parts, [&](size_t task) {
        const size_t first = task / parts * tile;
        const size_t count = std::min(tile, rows - first);
        const size_t part = task % parts;
        const size_t col = (n_ / 4 * part / parts) * 4;
        const size_t end = part + 1 == parts ? n_ : (n_ / 4 * (part + 1) / parts) * 4;
        thread_local std::vector<uint8_t> lhs;
        lhs.resize(kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(count, k_, 4, 8, 1));
        kai_run_lhs_quant_pack_qai8dxp_f32(count, k_, 4, 8, 1, 0, x + first*k_, k_*sizeof(float), lhs.data());
        kai_run_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm(
            count, end - col, k_, lhs.data(),
            packed_.data() + kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm(col, k_),
            y + first*n_ + col, n_*sizeof(float),
            sizeof(float), std::numeric_limits<float>::lowest(), std::numeric_limits<float>::max());
      });
    });
  }

 private:
  void Project(const Ort::KernelContext& ctx, const float* x, const int8_t* w,
               const float* scales, float* y) const {
    thread_local std::vector<int8_t> quantized;
    quantized.resize(k_);
    const auto* activation = quantized.data();
    const float scale = QuantizeVector(x, k_, quantized.data());
    const size_t tasks = std::min<size_t>(4, (n_ + 255) / 256);
    Parallel(ctx, tasks, [&](size_t task) {
      size_t col = task * n_ / tasks;
      const size_t end = (task + 1) * n_ / tasks;
      if (dot_four_) {
        for (; col + 4 <= end; col += 4) {
          int32_t sums[4];
          DotFour(activation, w + col*k_, k_, sums);
          for (size_t i = 0; i < 4; ++i) y[col + i] = (scale * scales[col + i]) * sums[i];
        }
      }
      for (; col < end; ++col) y[col] = (scale * scales[col]) * Dot(activation, w + col*k_, k_);
    });
  }

  size_t n_, k_;
  bool dot_four_ = false;
  bool split_columns_ = false;
  std::once_flag pack_once_;
  std::vector<uint8_t> packed_;
  std::mutex projection_mutex_;
  std::vector<std::unique_ptr<float[]>> projections_;
};

struct MemoW8Op : Ort::CustomOpBase<MemoW8Op, W8Linear, true> {
  const char* GetName() const { return "MemoW8Linear"; }
  size_t GetInputTypeCount() const { return 4; }
  ONNXTensorElementDataType GetInputType(size_t i) const {
    if (i == 1) return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
    if (i == 3) return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  }
  size_t GetOutputTypeCount() const { return 1; }
  ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
  OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo* info, void** kernel) const noexcept {
    return Guard([&] { *kernel = new W8Linear(info, true); });
  }
};

struct W8Op : Ort::CustomOpBase<W8Op, W8Linear, true> {
  const char* GetName() const { return "W8Linear"; }
  size_t GetInputTypeCount() const { return 3; }
  ONNXTensorElementDataType GetInputType(size_t i) const {
    return i == 1 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  }
  size_t GetOutputTypeCount() const { return 1; }
  ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
  OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo* info, void** kernel) const noexcept {
    return Guard([&] { *kernel = new W8Linear(info); });
  }
};
#include "encoder_window.h"
#include "stream_attention.h"
#include "fp16_head.h"
#include "nucleus_sample.h"
#include "decode_state.h"
}  // namespace

namespace sherpa_onnx {
void RegisterMossNeonOps(Ort::SessionOptions& options) {
    if (!(getauxval(AT_HWCAP) & HWCAP_ASIMDDP) || !(getauxval(AT_HWCAP2) & HWCAP2_I8MM)) {
      throw std::runtime_error("MOSS W8Linear requires ARM DotProd and I8MM");
    }
    static const W8Op op;
    static const MemoW8Op memo;
    static const WindowAttentionOp window;
    static const StepAttentionOp step_attention;
    static const CodecAttentionOp codec_attention;
    static const CodecAttentionLimitOp codec_attention_limit;
    static const NucleusSampleOp nucleus;
    static const AppendKvOp append_kv;
    static const FrameEmbeddingOp frame_embedding;
    static const F16HeadOp f16_head;
    static Ort::CustomOpDomain domain = [] {
      Ort::CustomOpDomain registered("transai.moss");
      registered.Add(&op);
      registered.Add(&memo);
      registered.Add(&window);
      registered.Add(&step_attention);
      registered.Add(&codec_attention);
      registered.Add(&codec_attention_limit);
      registered.Add(&nucleus);
      registered.Add(&append_kv);
      registered.Add(&frame_embedding);
      registered.Add(&f16_head);
      return registered;
    }();
    options.Add(domain);
}
}  // namespace sherpa_onnx

