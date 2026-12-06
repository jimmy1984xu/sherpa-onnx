#pragma once
#include "resident_opencl.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace moss::gpu {

class ResidentCodec {
 public:
  static constexpr int kSamples = 3840;
  static constexpr int kChannels = 2;
  static constexpr int kBooks = 16;

  ResidentCodec(Device& device, const transai::aot::Mapping& weights, const std::string& root,
                int max_decode_frames, int max_encode_frames, bool encode_mmul, int decode_ffn_drop)
      : device_(device), program_(device.Program(root, "codec.clbin")),
        weights_(device.MakeDeviceBuffer(weights.size(), weights.data())),
        max_decode_(max_decode_frames), max_encode_(max_encode_frames),
        decode_ffn_drop_(decode_ffn_drop),
        encode_mmul_(encode_mmul),
        residual_(Floats(MaxRows() * 256)), qkv_(Floats(MaxRows() * 768)),
        query_(Floats(MaxRows() * 256)), context_(Floats(MaxRows() * 256)),
        linear_(Floats(MaxRows() * 1024)), patches_(Floats(MaxRows() * 768)),
        quant_(device.MakeDeviceBuffer(MaxRows() * 1024 * sizeof(uint16_t))),
        scales_(Floats(MaxRows())), zeros_(device.MakeDeviceBuffer(MaxRows() * sizeof(int))),
        keys_(Floats(CacheSlots() * 256)), values_(Floats(CacheSlots() * 256)),
        position_(device.MakeBuffer(4 * sizeof(int))), rope_table_(Floats(16384 * 64)),
        scores_(encode_mmul_ ? Floats(AttentionCount()) : Mem(nullptr, device_.cl.ReleaseMemObject)),
        probabilities_(encode_mmul_ ? device.MakeDeviceBuffer(AttentionCount() * sizeof(uint16_t)) :
                                       Mem(nullptr, device_.cl.ReleaseMemObject)),
        normalizer_(encode_mmul_ ? Floats(4 * AttentionRows()) : Mem(nullptr, device_.cl.ReleaseMemObject)) {
    if (max_decode_ < 1 || max_encode_ < 1 || decode_ffn_drop_ < 0 || decode_ffn_drop_ > kLayers.back())
      throw std::invalid_argument("invalid codec capacity or decoder depth");
    const auto table = device_.MakeKernel(program_, "codec_rope_table");
    device_.Arguments(table.get(), rope_table_.get());
    const size_t work = 16384 * 32, local = 64;
    Check(device_.cl.EnqueueNDRangeKernel(device_.queue.get(), table.get(), 1, nullptr,
                                         &work, &local, 0, nullptr, nullptr), "initialize codec RoPE table");
  }

  void Reset() {
    const std::array<int, 4> zero{};
    device_.Write(position_, zero.data(), sizeof(zero));
  }

  void RecordDecode(transai::opencl::CommandBuffer& plan, cl_mem codes, cl_mem pcm,
                    int frames, int begin, int window_cap = 0, int books = kBooks) {
    if (frames < 1 || frames > max_decode_ || begin < 0) throw std::invalid_argument("invalid codec block");
    auto embed = device_.MakeKernel(program_, "codec_embed");
    auto linear = device_.MakeKernel(program_, "codec_quantizer_linear");
    device_.Record(plan, embed.get(), frames * 512, 64, weights_.get(), codes, linear_.get(), begin, books);
    // The first upsampling patch transposes features and must read a different buffer.
    device_.Record(plan, linear.get(), frames * 768, 64, weights_.get(), linear_.get(), qkv_.get(), 0);
    RecordBlocks(plan, qkv_.get(), pcm, frames, false, window_cap);
  }

  void RecordEncode(transai::opencl::CommandBuffer& plan, cl_mem pcm, cl_mem codes, int samples, int books = kBooks, int stride = 0) {
    if (!stride) stride = samples;
    if (stride < samples) throw std::invalid_argument("invalid codec input stride");
    const int frames = (samples + kSamples - 1) / kSamples;
    if (samples < 1 || frames > max_encode_) throw std::invalid_argument("invalid reference length");
    auto input = device_.MakeKernel(program_, "codec_pcm_input");
    const size_t pcm_count = size_t(frames) * kSamples * 2;
    device_.Record(plan, input.get(), pcm_count, 64, pcm, patches_.get(), samples, int(pcm_count), stride);
    RecordBlocks(plan, patches_.get(), patches_.get(), frames, true, 0);
    auto linear = device_.MakeKernel(program_, "codec_quantizer_linear");
    auto lfq = device_.MakeKernel(program_, "codec_lfq");
    device_.Record(plan, linear.get(), frames * 512, 64, weights_.get(), patches_.get(), linear_.get(), 1);
    device_.Record(plan, lfq.get(), frames * 64, 64, weights_.get(), linear_.get(), codes, books);
  }

 private:
  static constexpr std::array<int, 4> kLayers{4, 2, 2, 4};
  static constexpr std::array<int, 4> kWindows{500, 800, 1200, 1600};
  static constexpr std::array<int, 4> kMultipliers{4, 8, 16, 32};

  int AttentionRows() const { return std::max(256, max_decode_ * 32); }
  size_t AttentionCount() const { return size_t(4 * AttentionRows()) * (1600 + AttentionRows()); }
  size_t MaxRows() const { return 32 * size_t(std::max(max_decode_, max_encode_)); }
  size_t CacheSlots() const {
    size_t decode = 0, encode = 0;
    for (int stage = 0; stage < 4; ++stage) {
      decode += kLayers[stage] * (kWindows[stage] + max_decode_ * kMultipliers[stage]);
      encode += kLayers[stage] * (kWindows[3 - stage] + max_encode_ * kMultipliers[3 - stage]);
    }
    return std::max(decode, encode);
  }
  Mem Floats(size_t count) { return device_.MakeDeviceBuffer(count * sizeof(float)); }

  void RecordBlocks(transai::opencl::CommandBuffer& plan, cl_mem initial, cl_mem final,
                    int frames, bool encode, int window_cap) {
    const auto patch = device_.MakeKernel(program_, "codec_patch");
    const auto quant = device_.MakeKernel(program_, "codec_quant");
    const auto mul = device_.MakeKernel(program_, encode ? "codec_mmul_fp16" : "codec_mmul_i8");
    const auto rope = device_.MakeKernel(program_, "codec_rope");
    const auto attention = device_.MakeKernel(program_, "codec_attention");
    const bool tiled = encode && encode_mmul_;
    const auto scores = tiled ? device_.MakeKernel(program_, "codec_scores_mmul") :
                               Object<cl_kernel>(nullptr, device_.cl.ReleaseKernel);
    const auto softmax = tiled ? device_.MakeKernel(program_, "codec_softmax_mmul") :
                                Object<cl_kernel>(nullptr, device_.cl.ReleaseKernel);
    const auto values = tiled ? device_.MakeKernel(program_, "codec_values_mmul") :
                               Object<cl_kernel>(nullptr, device_.cl.ReleaseKernel);
    const auto advance = device_.MakeKernel(program_, "codec_advance");

    const std::array<int, 4> inputs = encode ? std::array<int, 4>{240, 768, 768, 768} :
                                               std::array<int, 4>{192, 384, 384, 384};
    const std::array<int, 4> outputs = encode ? std::array<int, 4>{384, 384, 384, 192} :
                                                std::array<int, 4>{768, 768, 768, 240};
    const std::array<size_t, 2> local{16, 1}, head_local{64, 1};
    cl_mem w = weights_.get(), x = residual_.get(), q = quant_.get(), s = scales_.get();
    cl_mem z = zeros_.get(), p = linear_.get(), kv = qkv_.get(), start = position_.get();
    int layer = encode ? 12 : 0, matrix = encode ? 56 : 0, cache = 0;
    for (int stage = 0; stage < 4; ++stage) {
      const int patch_size = stage == 0 ? (encode ? 1 : 4) : 2;
      const int direction = encode ? 3 - stage : stage;
      const int window = window_cap > 0 ? std::min(window_cap, kWindows[direction]) : kWindows[direction];
      const int capacity = kWindows[direction] + kMultipliers[direction] * (encode ? max_encode_ : max_decode_);
      const int rows = frames * kMultipliers[direction];
      const size_t work = size_t(rows) * 64;
      const std::array<size_t, 2> hw{work, 4};
      const auto prepare = [&](cl_mem in, int step, int width) {
        device_.Record(plan, quant.get(), work, 64, w, x, in, q, s, z,
                       step == 5 ? layer - 1 : std::min(layer, 23), step, width, rows, int(encode));
      };
      const auto project = [&](cl_mem out, int width, int columns) {
        const std::array<size_t, 2> global{size_t(columns), (size_t(rows) + 15) / 16};
        device_.Record2D(plan, mul.get(), global, local, w, q, s, z, out, matrix++, rows, width, columns);
      };
      if (patch_size != 1) {
        const int total = rows * inputs[stage];
        device_.Record(plan, patch.get(), size_t(total + 63) / 64 * 64, 64,
                       stage == 0 ? initial : p, patches_.get(), total, inputs[stage], patch_size, int(encode));
      }
      prepare(patches_.get(), 1, inputs[stage]);
      project(x, inputs[stage], 256);
      const int ffn_skipped = (!encode && stage == 3) ? decode_ffn_drop_ : 0;
      const int layer_count = kLayers[stage];
      bool previous_ffn = false;
      for (int l = 0; l < layer_count; ++l, ++layer) {
        // Fold the previous layer's scaled FFN residual into this normalization.
        prepare(previous_ffn ? p : x, previous_ffn ? 4 : 0, 256);
        project(kv, 256, 768);
        device_.Record2D(plan, rope.get(), hw, head_local, kv, query_.get(), keys_.get(), values_.get(),
                         start, rope_table_.get(), stage, cache, capacity, int(tiled));
        if (tiled) {
          for (int offset = 0; offset < rows; offset += AttentionRows()) {
            const int count = std::min(AttentionRows(), rows - offset);
            const int stride = count + window - 1;
            const std::array<size_t, 3> score_work{size_t(stride + 15) / 16 * 16, (size_t(count) + 15) / 16, 4};
            const std::array<size_t, 3> value_work{64, (size_t(count) + 15) / 16, 4};
            device_.Record3D(plan, scores.get(), score_work, {16, 1, 1}, query_.get(), keys_.get(),
                             scores_.get(), start, stage, cache, capacity, window, count, stride, offset);
            device_.Record2D(plan, softmax.get(), {size_t(count) * 64, 4}, head_local, scores_.get(),
                             probabilities_.get(), normalizer_.get(), start, stage, window, count, stride, offset);
            device_.Record3D(plan, values.get(), value_work, {16, 1, 1}, probabilities_.get(),
                             normalizer_.get(), values_.get(), context_.get(), start, stage, cache,
                             capacity, window, count, stride, offset);
          }
        } else {
          device_.Record2D(plan, attention.get(), hw, head_local, query_.get(), keys_.get(), values_.get(),
                           context_.get(), start, stage, cache, capacity, window);
        }
        prepare(context_.get(), 1, 256);
        project(p, 256, 256);
        previous_ffn = l < layer_count - ffn_skipped;
        if (previous_ffn) {
          prepare(p, 2, 256);
          project(p, 256, 1024);
          prepare(p, 3, 1024);
          project(p, 1024, 256);
        } else {
          prepare(p, 6, 256);
          matrix += 2;
        }
        cache += capacity;
      }
      prepare(previous_ffn ? p : x, previous_ffn ? 5 : 1, 256);
      project(stage == 3 && !encode ? final : p, 256, outputs[stage]);
      device_.Record(plan, advance.get(), 1, 1, start, stage, rows);
    }
    if (encode) {
      const int total = frames * 768;
      device_.Record(plan, patch.get(), size_t(total + 63) / 64 * 64, 64,
                     p, final, total, 768, 4, 1);
      // After this reshape, the encoder uses patches_ directly for LFQ.
    }
  }

  Device& device_;
  Object<cl_program> program_;
  Mem weights_;
  int max_decode_, max_encode_, decode_ffn_drop_;
  bool encode_mmul_;
  Mem residual_, qkv_, query_, context_, linear_, patches_;
  Mem quant_, scales_, zeros_;
  Mem keys_, values_, position_, rope_table_, scores_, probabilities_, normalizer_;
};

}  // namespace moss::gpu
