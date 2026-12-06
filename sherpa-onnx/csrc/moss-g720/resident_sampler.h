#pragma once
#include "resident_opencl.h"
#include "local_sampler_offsets.cl"

#include <cstdint>

namespace moss::gpu {

constexpr int kHidden = 768, kCodebooks = 16, kBins = 1024;
constexpr int kEmbeddingRows = 2 + (kCodebooks - 1) * kBins;

class ResidentSampler {
 public:
  struct Tuning {
    bool packed_tail;
    bool split_tail_k;
    bool pair_opening_heads;
    bool skip_finished;
  };

  ResidentSampler(Device& device, const transai::aot::Mapping& binary, const std::string& root,
                  cl_mem hidden, cl_mem seen, cl_mem random, cl_mem tokens, Tuning tuning)
      : device_(device), program_(device.Program(root, "sampler.clbin")),
        weights_(device.MakeDeviceBuffer(binary.size(), binary.data())),
        hidden_(hidden), seen_(seen), random_(random), tokens_(tokens),
        residual_(device.MakeDeviceBuffer(kCodebooks * kHidden * sizeof(float))),
        x_(device.MakeDeviceBuffer(kCodebooks * kHidden * sizeof(float))),
        x_half_(device.MakeDeviceBuffer(kCodebooks * kHidden * sizeof(uint16_t))),
        q_(device.MakeDeviceBuffer(kCodebooks * kHidden * 4)), scale_(device.MakeDeviceBuffer(3 * kCodebooks * sizeof(float))),
        tail_query_(device.MakeDeviceBuffer(kCodebooks * kHidden * sizeof(float))),
        qkv_(device.MakeDeviceBuffer(3 * kHidden * sizeof(float))),
        qkv_cache_(device.MakeDeviceBuffer(kEmbeddingRows * 3 * kHidden * sizeof(float))),
        keys_(device.MakeDeviceBuffer(17 * kHidden * sizeof(float))),
        values_(device.MakeDeviceBuffer(17 * kHidden * sizeof(float))),
        projection_(device.MakeDeviceBuffer(kCodebooks * 4 * kHidden * sizeof(float))),
        logits_(device.MakeDeviceBuffer(kCodebooks * kBins * sizeof(float))),
        eos_skip_(tuning.skip_finished),
        tail_four_(tuning.packed_tail || tuning.split_tail_k),
        tail_split_k_(tuning.split_tail_k),
        pair_opening_heads_(tuning.pair_opening_heads) {
    PrepareEmbeddingCache();
  }

  void RecordInto(transai::opencl::CommandBuffer& target, int books,
                  int exact, int refinement, bool hold_tail) {
    if (books < 1 || books > kCodebooks || exact < 0 || exact > books || refinement < 0 || refinement > 4 ||
        (exact == 0 && (!hold_tail || refinement == 0)))
      throw std::invalid_argument("invalid sampling codebook count or refinement count");
    if (hold_tail && exact == books)
      throw std::invalid_argument("held codebooks require a sequential prefix");
    Record(target, books, exact, refinement, hold_tail);
  }

 private:
  void PrepareEmbeddingCache() {
    const auto prepare = Kernel("sampler_prepare");
    const auto project = Kernel("sampler_qkv_cache");
    cl_mem w = weights_.get(), r = residual_.get();
    auto cache_q = device_.MakeDeviceBuffer(kEmbeddingRows * kHidden);
    auto cache_scale = device_.MakeDeviceBuffer(kEmbeddingRows * sizeof(float));
    device_.Arguments(prepare.get(), w, r, r, cache_q.get(), cache_scale.get(), 4, 0, 0, 4 * kHidden);
    const size_t prepare_global = 64 * kEmbeddingRows, prepare_local = 64;
    Check(device_.cl.EnqueueNDRangeKernel(device_.queue.get(), prepare.get(), 1, nullptr,
                                         &prepare_global, &prepare_local, 0, nullptr, nullptr),
          "embedding quantization dispatch");
    device_.Arguments(project.get(), w, cache_q.get(), cache_scale.get(), qkv_cache_.get(), kEmbeddingRows);
    const size_t global[] = {3 * kHidden, (kEmbeddingRows + 15) / 16};
    const size_t local[] = {16, 1};
    Check(device_.cl.EnqueueNDRangeKernel(device_.queue.get(), project.get(), 2, nullptr,
                                         global, local, 0, nullptr, nullptr),
          "embedding MMUL dispatch");
  }

  void Record(transai::opencl::CommandBuffer& target, int books, int exact,
              int refinement, bool hold_tail) {
    const auto emit = [&](auto&&... args) { device_.Record(target, args...); };
    auto input = Kernel("sampler_input");
    auto prepare = Kernel("sampler_prepare");
    auto mul = Kernel("sampler_mmul");
    auto attention = Kernel("sampler_attention");
    auto finish = Kernel("sampler_finish");
    auto text = Kernel("sampler_text");
    auto head = Kernel("sampler_head");
    auto audio = Kernel("sampler_audio");
    cl_mem w = weights_.get(), x = x_.get(), xh = x_half_.get(), q = q_.get(), s = scale_.get();
    cl_mem r = residual_.get(), z = projection_.get(), qkv = qkv_.get();
    const auto prepare_opening = [&] {
      emit(input.get(), 64, 64, hidden_, r);
      emit(prepare.get(), 64, 64, w, r, r, q, s, 0, 0, 0, 4 * kHidden);
      emit(mul.get(), 2304 / 16 * kStepGroup, kStepGroup, w, q, s, qkv, W0, S0, B0, kHidden, 2304, 1, tokens_, 0);
    };
    const bool pair_opening = pair_opening_heads_ && exact > 0;
    if (pair_opening) {
      const auto cache = Kernel("sampler_tail_cache");
      const auto attend_pair = Kernel("sampler_tail_attention");
      prepare_opening();
      device_.Record2D(target, cache.get(), {kHidden, 2}, {64, 1}, w, qkv_cache_.get(), tokens_, qkv,
                       r, keys_.get(), values_.get(), tail_query_.get(), -1);
      device_.Record2D(target, attend_pair.get(), {kHidden, 2}, {64, 1}, tail_query_.get(),
                       keys_.get(), values_.get(), x, -1);
      const auto project_pair = [&](int weight, int scale, int bias, int width, int columns) {
        emit(mul.get(), size_t(columns) / 16 * kStepGroup, kStepGroup, w, q, s, z,
             weight, scale, bias, width, columns, 2, tokens_, 0);
      };
      emit(prepare.get(), 128, 64, w, r, x, q, s, 1, 1, 0, 4 * kHidden);
      project_pair(W1, S1, B1, kHidden, kHidden);
      emit(prepare.get(), 128, 64, w, r, z, q, s, 2, 1, 0, 4 * kHidden);
      project_pair(W2, S2, B2, kHidden, 4 * kHidden);
      emit(prepare.get(), 128, 64, w, r, z, q, s, 3, 1, 0, 4 * kHidden);
      project_pair(W3, S3, B3, 4 * kHidden, kHidden);
      emit(finish.get(), 128, 64, w, r, z, x, xh, q, s, 1);
      emit(text.get(), 64, 64, w, x, random_, tokens_);
      const int can_stop = int(eos_skip_);
      emit(head.get(), kBins / 16 * kStepGroup, kStepGroup, w, q, s, seen_, logits_.get(), 0, 2, tokens_, can_stop);
      emit(audio.get(), 128, 128, logits_.get(), random_, tokens_, 0, seen_, 0, kGreedyFrom, can_stop);
    }
    for (int step = pair_opening ? 2 : 0; step <= exact; ++step) {
      const int can_stop = eos_skip_ && step > 0;
      if (step == 0) prepare_opening();
      emit(attention.get(), 64 * 12, 64, w, qkv, qkv_cache_.get(), tokens_, r,
           keys_.get(), values_.get(), x, step, can_stop);
      emit(prepare.get(), 64, 64, w, r, x, q, s, 1, 0, 0, 4 * kHidden);
      emit(mul.get(), kHidden / 16 * kStepGroup, kStepGroup, w, q, s, z, W1, S1, B1,
           kHidden, kHidden, 1, tokens_, can_stop);
      emit(prepare.get(), 64, 64, w, r, z, q, s, 2, 0, 0, 4 * kHidden);
      emit(mul.get(), 4 * kHidden / 16 * kStepGroup, kStepGroup, w, q, s, z, W2, S2, B2,
           kHidden, 4 * kHidden, 1, tokens_, can_stop);
      emit(prepare.get(), 64, 64, w, r, z, q, s, 3, 0, 0, 4 * kHidden);
      emit(mul.get(), kHidden / 16 * kStepGroup, kStepGroup, w, q, s, z, W3, S3, B3,
           4 * kHidden, kHidden, 1, tokens_, can_stop);
      emit(finish.get(), 64, 64, w, r, z, x, xh, q, s, int(step != 0));
      if (step == 0) {
        emit(text.get(), 64, 64, w, x, random_, tokens_);
      } else {
        emit(head.get(), kBins / 16 * kStepGroup, kStepGroup, w, q, s, seen_, logits_.get(), step - 1, 0, tokens_, can_stop);
        emit(audio.get(), 128, 128, logits_.get(), random_, tokens_, step - 1, seen_, 0, kGreedyFrom, can_stop);
      }
    }
    if (exact < books) {
      if (!hold_tail) {
        // Seed the tail heads from the last sequential local representation.
        const auto remaining = size_t(books - exact);
        RecordHeads(target, head.get(), remaining, exact, false);
        device_.Record2D(target, audio.get(), {128, remaining}, {128, 1},
                         logits_.get(), random_, tokens_, exact, seen_, 0, kGreedyFrom, int(eos_skip_));
      }
      if (refinement) RecordTail(target, books - exact, exact, refinement);
    }
  }

  void RecordTail(transai::opencl::CommandBuffer& plan, int rows, int prefix, int passes) {
    const auto cache = Kernel("sampler_tail_cache");
    const auto attention = Kernel("sampler_tail_attention");
    const auto prepare = Kernel("sampler_prepare");
    const auto mul = Kernel(tail_split_k_ ? "sampler_tail_split_k" :
                            (tail_four_ ? "sampler_mmul" : "sampler_tail_mmul"));
    const auto finish = Kernel("sampler_finish");
    const auto head = Kernel("sampler_head");
    const auto audio = Kernel("sampler_audio");
    cl_mem w = weights_.get(), r = residual_.get(), x = x_.get(), z = projection_.get();
    cl_mem q = q_.get(), s = scale_.get(), xh = x_half_.get();
    const auto batch = size_t(rows);
    const auto project = [&](int width, int columns, int weight, int scale, int bias) {
      if (tail_split_k_) {
        device_.Record(plan, mul.get(), size_t(columns) * 4, 64,
                       w, q, s, z, weight, scale, bias, width, columns, rows, tokens_, int(eos_skip_));
      } else if (tail_four_) {
        device_.Record2D(plan, mul.get(), {size_t(columns) / 16 * kStepGroup, (batch + 3) / 4}, {kStepGroup, 1},
                         w, q, s, z, weight, scale, bias, width, columns, rows, tokens_, int(eos_skip_));
      } else {
        device_.Record2D(plan, mul.get(), {size_t(columns), (batch + 15) / 16}, {16, 1},
                         w, q, s, z, weight, scale, bias, width, columns, rows);
      }
    };
    for (int pass = 0; pass < passes; ++pass) {
      device_.Record2D(plan, cache.get(), {kHidden, batch}, {64, 1}, w, qkv_cache_.get(), tokens_, qkv_.get(),
                       r, keys_.get(), values_.get(), tail_query_.get(), prefix);
      device_.Record2D(plan, attention.get(), {kHidden, batch}, {64, 1}, tail_query_.get(),
                       keys_.get(), values_.get(), x, prefix);
      device_.Record(plan, prepare.get(), batch * 64, 64, w, r, x, q, s, 1, 1, 0, 4 * kHidden);
      project(kHidden, kHidden, W1, S1, B1);
      device_.Record(plan, prepare.get(), batch * 64, 64, w, r, z, q, s, 2, 1, 0, 4 * kHidden);
      project(kHidden, 4 * kHidden, W2, S2, B2);
      device_.Record(plan, prepare.get(), batch * 64, 64, w, r, z, q, s, 3, 1, 0, 4 * kHidden);
      project(4 * kHidden, kHidden, W3, S3, B3);
      device_.Record(plan, finish.get(), batch * 64, 64, w, r, z, x, xh, q, s, 1);
      RecordHeads(plan, head.get(), batch, prefix, true);
      device_.Record2D(plan, audio.get(), {128, batch}, {128, 1}, logits_.get(), random_, tokens_, prefix,
                       seen_, 0, kGreedyFrom, int(eos_skip_));
    }
  }

  void RecordHeads(transai::opencl::CommandBuffer& plan, cl_kernel kernel, size_t rows,
                   int first, bool distinct) {
    device_.Record2D(plan, kernel, {kBins / 16 * kStepGroup, rows}, {kStepGroup, 1}, weights_.get(), q_.get(), scale_.get(),
                    seen_, logits_.get(), first, int(distinct), tokens_, int(eos_skip_));
  }

  Object<cl_kernel> Kernel(const char* name) {
    return device_.MakeKernel(program_, name);
  }

  Device& device_;
  Object<cl_program> program_;
  Mem weights_;
  cl_mem hidden_, seen_, random_, tokens_;
  Mem residual_, x_, x_half_, q_, scale_, tail_query_, qkv_, qkv_cache_, keys_, values_, projection_, logits_;
  static constexpr int kGreedyFrom = kCodebooks;
  static constexpr size_t kStepGroup = 64;
  bool eos_skip_;
  bool tail_four_, tail_split_k_;
  bool pair_opening_heads_;
};

}  // namespace moss::gpu
