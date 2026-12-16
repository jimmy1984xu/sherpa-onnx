#pragma once
#include "resident_opencl.h"

#include <algorithm>
#include <array>

namespace moss::gpu {

class ResidentGlobal {
 public:
  static constexpr int kWidth = 768, kLayers = 12;
  static constexpr int kCapacity = 1024;

  struct Tuning {
    int w4_from;
    int grouped_from;
    bool grouped_down_w4;
    bool fused_attention;
  };

  ResidentGlobal(Device& device, const transai::aot::Mapping& weights, const std::string& root,
                 int maximum_prompt, Tuning tuning)
      : device_(device), program_(device.Program(root, "global.clbin")),
        weights_(device.MakeDeviceBuffer(weights.size(), weights.data())),
        residual_(device.MakeDeviceBuffer(maximum_prompt * kWidth * sizeof(float))),
        qkv_(device.MakeDeviceBuffer(maximum_prompt * kWidth * 3 * sizeof(float))),
        attention_(device.MakeDeviceBuffer(maximum_prompt * kWidth * sizeof(float))),
        query_(device.MakeDeviceBuffer(maximum_prompt * kWidth * sizeof(float))),
        projection_(device.MakeDeviceBuffer(maximum_prompt * kWidth * 4 * sizeof(float))),
        quantized_(device.MakeDeviceBuffer(maximum_prompt * kWidth * 4)),
        scale_(device.MakeDeviceBuffer(std::max(maximum_prompt, 96) * sizeof(float))),
        zero_(device.MakeDeviceBuffer(maximum_prompt * sizeof(int))),
        keys_(device.MakeDeviceBuffer(size_t(kLayers) * kCapacity * kWidth * sizeof(float))),
        values_(device.MakeDeviceBuffer(size_t(kLayers) * kCapacity * kWidth * sizeof(float))),
        position_(device.MakeBuffer(sizeof(int))),
        prior_ffn_input_(device.MakeDeviceBuffer(kLayers * kWidth * sizeof(float))),
        ffn_down_cache_(device.MakeDeviceBuffer(kLayers * kWidth * sizeof(float))),
        ffn_flags_(device.MakeBuffer(2 * kLayers * sizeof(int))),
        ffn_quantized_(nullptr, device.cl.ReleaseMemObject), ffn_scale_(nullptr, device.cl.ReleaseMemObject),
        maximum_prompt_(maximum_prompt), w4_from_(tuning.w4_from),
        fused_attention_(tuning.fused_attention), grouped_down_w4_(tuning.grouped_down_w4) {
    if (w4_from_ < 0 || w4_from_ > kLayers)
      throw std::invalid_argument("Invalid global W4 layer");
    if (tuning.grouped_from) {
      const int first = tuning.grouped_from;
      if (first < 1 || first > kLayers)
        throw std::invalid_argument("Invalid global grouped FFN layer");
      grouped_ffn_from_ = first - 1;
      ffn_quantized_ = device_.MakeDeviceBuffer(4 * kWidth);
      ffn_scale_ = device_.MakeDeviceBuffer((4 * kWidth / 64) * sizeof(float));
    }
    if (grouped_down_w4_ && grouped_ffn_from_ == kLayers)
      throw std::invalid_argument("Invalid grouped W4 down projection plan");
  }

  void Reset(int position = 0) {
    if (position < 0 || position >= kCapacity)
      throw std::invalid_argument("invalid global position");
    device_.Write(position_, &position, sizeof(position));
  }

  void Record(transai::opencl::CommandBuffer& target, cl_mem ids, cl_mem hidden,
              int rows, bool generated, cl_mem generation_state = nullptr) {
    if (rows < 1 || rows > maximum_prompt_ || (generated && rows != 1))
      throw std::invalid_argument("invalid MOSS global row count");
    const bool symmetric = rows == 1;
    const int skip_finished = generation_state != nullptr;
    const cl_mem state = skip_finished ? generation_state : position_.get();
    const auto embed = device_.MakeKernel(program_, "global_embed");
    const auto quant = device_.MakeKernel(program_, "global_quant");
    const auto matmul = device_.MakeKernel(program_, symmetric ? "global_step_mmul" : "global_batch_mmul");
    Object<cl_kernel> step_w4(nullptr, device_.cl.ReleaseKernel);
    if (generated) step_w4 = device_.MakeKernel(program_, "global_step_w4_mmul");
    Object<cl_kernel> grouped_up(nullptr, device_.cl.ReleaseKernel);
    Object<cl_kernel> grouped_down(nullptr, device_.cl.ReleaseKernel);
    if (generated && grouped_ffn_from_ < kLayers) {
      grouped_up = device_.MakeKernel(program_, "global_ffn_group_up");
      grouped_down = device_.MakeKernel(program_, "global_ffn_group_down");
    }
    const bool fuse = generated && fused_attention_;
    Object<cl_kernel> rope(nullptr, device_.cl.ReleaseKernel);
    if (!fuse) rope = device_.MakeKernel(program_, "global_rope");
    const auto attend = device_.MakeKernel(program_, fuse ? "global_step_attention" : "global_attention");
    const auto finish = device_.MakeKernel(program_, "global_finish");
    const auto advance = device_.MakeKernel(program_, "global_advance");

    constexpr size_t local = 64;
    const size_t work = size_t(rows) * local;
    const std::array<size_t, 2> head_work{work, 12}, head_local{local, 1};
    cl_mem weights = weights_.get(), x = residual_.get(), q = quantized_.get(), s = scale_.get();
    cl_mem z = zero_.get(), projection = projection_.get(), position = position_.get();
    cl_mem qkv = qkv_.get(), a = attention_.get(), keys = keys_.get(), values = values_.get();
    // These arguments are required by the frozen global.clbin kernel signatures.
    constexpr float reuse = 0.f;
    device_.Record(target, embed.get(), work, local, weights, ids, x, int(generated));
    for (int layer = 0; layer < kLayers; ++layer) {
      const bool layer_w4 = step_w4 && layer >= w4_from_;
      const auto prepare = [&](cl_mem input, int step) {
        device_.Record(target, quant.get(), work, local, weights, x, input, q, s, z, layer, step, int(symmetric),
                       0, int(layer_w4), prior_ffn_input_.get(), ffn_flags_.get(), reuse);
      };
      const auto project = [&](cl_mem output, int op, int k, int n) {
        if (symmetric) {
          const size_t step_work = size_t(n) / 16 * local;
          if (layer_w4 && op >= 2) {
            device_.Record(target, step_w4.get(), step_work, local, weights, q, s, output,
                           layer, op, k, n, state, skip_finished);
          } else {
            device_.Record(target, matmul.get(), step_work, local, weights, q, s, output, layer, op, k, n, rows,
                           ffn_down_cache_.get(), ffn_flags_.get(), reuse, state, skip_finished);
          }
        } else {
          device_.Record2D(target, matmul.get(), {size_t(n), (size_t(rows) + 15) / 16}, {16, 1},
                           weights, q, s, z, output, layer, op, rows, k, n);
        }
      };
      // Fold the previous projection residual into the next layer's input normalization.
      prepare(layer ? projection : x, layer ? 4 : 0);
      project(qkv, 0, kWidth, kWidth * 3);
      if (fuse) {
        device_.Record2D(target, attend.get(), {12 * local, size_t(rows)}, {local, 1},
                         weights, qkv, keys, values, a, position, layer, q, s, 0, state, skip_finished);
      } else {
        device_.Record2D(target, rope.get(), head_work, head_local, weights, qkv, query_.get(), keys, values,
                         position, layer, 0, 0, position);
        device_.Record2D(target, attend.get(), head_work, head_local, query_.get(), keys, values, a,
                         position, layer, 0, 0, position);
      }
      prepare(a, 1);
      project(projection, 1, kWidth, kWidth);
      prepare(projection, 2);
      if (grouped_up && layer >= grouped_ffn_from_ && (!layer_w4 || grouped_down_w4_)) {
        device_.Record(target, grouped_up.get(), 4 * kWidth, local, weights, q, s, ffn_quantized_.get(),
                       ffn_scale_.get(), layer, state, skip_finished, 0, 0);
        device_.Record(target, grouped_down.get(), (kWidth / 16) * local, local,
                       weights, ffn_quantized_.get(), ffn_scale_.get(), projection, layer, state, skip_finished,
                       int(layer_w4 && grouped_down_w4_), 0, 0);
      } else {
        project(projection, 2, kWidth, 4 * kWidth);
        prepare(projection, 3);
        project(projection, 3, 4 * kWidth, kWidth);
      }
    }
    device_.Record(target, finish.get(), local, local,
                   weights, x, projection, hidden, rows - 1, 0, 0, position);
    device_.Record(target, advance.get(), 1, 1, position, rows, 0, position, state, skip_finished);
  }

 private:
  Device& device_;
  Object<cl_program> program_;
  Mem weights_, residual_, qkv_, attention_, query_, projection_, quantized_, scale_, zero_, keys_, values_;
  Mem position_, prior_ffn_input_, ffn_down_cache_, ffn_flags_, ffn_quantized_, ffn_scale_;
  int maximum_prompt_, w4_from_;
  int grouped_ffn_from_ = kLayers;
  bool fused_attention_, grouped_down_w4_;
};

}  // namespace moss::gpu
