#pragma once

#include <algorithm>
#include <array>
#include <unordered_map>

#include "sherpa-onnx/csrc/moss-g720/resident_opencl.h"

namespace sherpa_onnx::pocket {

using namespace ::moss::gpu;
using Clock = std::chrono::steady_clock;

inline double ElapsedSeconds(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

inline void Require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

using Plan = transai::opencl::CommandBuffer;
inline constexpr int kSamples = 1920;
inline constexpr int kPacketFrames = 8;

inline size_t Round(size_t size, size_t group = 64) {
  return (size + group - 1) / group * group;
}

struct CodecScratch {
  Mem a, b, c, x, quant, scales, keys, values, position;

  CodecScratch(Device& gpu, size_t floats, size_t quant_bytes, size_t quant_rows, int slots)
      : a(gpu.MakeDeviceBuffer(floats * 4)), b(gpu.MakeDeviceBuffer(floats * 4)),
        c(gpu.MakeDeviceBuffer(floats * 4)), x(gpu.MakeDeviceBuffer(floats * 4)),
        quant(gpu.MakeDeviceBuffer(quant_bytes)), scales(gpu.MakeDeviceBuffer(quant_rows * 4)),
        keys(gpu.MakeDeviceBuffer(2 * 512 * size_t(slots) * 2)),
        values(gpu.MakeDeviceBuffer(2 * 512 * size_t(slots) * 2)), position(gpu.MakeDeviceBuffer(4)) {}
};

class ResidentStages {
 public:
  ResidentStages(Device& gpu, const transai::aot::File& aot,
                 const std::string& model, const std::string& prefix)
      : gpu_(gpu), data_(nlohmann::json::parse(aot.Text(prefix + "resident.json"))),
        program_(gpu.Program(model, "pocket-resident.clbin")),
        weights_(LoadWeights(model + "/" + prefix + "resident.bin")),
        decoder_(gpu, kPacketFrames * kSamples * 128, kPacketFrames * kSamples * 192,
                 kPacketFrames * kSamples, 512),
        history_(Floats(16384)), head_a_(Floats(1536)), head_x_(Floats(512)),
        modulation_(Floats(1536)), head_q_(gpu.MakeDeviceBuffer(1024)), head_scale_(Floats(1)),
        condition_(gpu.MakeDeviceBuffer(512)), condition_scale_(Floats(1)),
        noise_(Floats(32)), frames_(Floats(kPacketFrames * 32)), rng_(Floats(625)),
        state_(Floats(4)), reference_(Floats(2)),
        ids_(gpu.MakeBuffer(50 * sizeof(int32_t), nullptr, CL_MEM_HOST_WRITE_ONLY)),
        packet_(gpu.MakeBuffer((kPacketFrames * kSamples + 2) * sizeof(uint32_t),
                               nullptr, CL_MEM_HOST_READ_ONLY)) {
    Require(data_.at("version") == 1, "Invalid resident Pocket model version");
  }

  const nlohmann::json& Metadata() const { return data_; }
  cl_mem Reference() const { return reference_.get(); }
  cl_mem State() const { return state_.get(); }
  cl_mem Noise() const { return noise_.get(); }
  cl_mem Frames() const { return frames_.get(); }
  cl_mem Rng() const { return rng_.get(); }
  const Mem& Packet() const { return packet_; }

  template <class... Args>
  void Run(Plan& plan, const char* name, size_t count, size_t group, const Args&... args) {
    gpu_.Record(plan, Kernel(name), count, group, args...);
  }

  template <class... Args>
  void Run2(Plan& plan, const char* name, std::array<size_t, 2> global,
            std::array<size_t, 2> local, const Args&... args) {
    gpu_.Record2D(plan, Kernel(name), global, local, args...);
  }

  void Text(Plan& plan, const std::vector<int32_t>& tokens, cl_mem output) {
    gpu_.Write(ids_, tokens.data(), tokens.size() * sizeof(int32_t));
    Run(plan, "pocket_text", tokens.size() * 1024, 64, weights_.get(), ids_.get(), output,
        Offset("text.embedding"), int(tokens.size()));
  }

  void Encode(Plan& plan, CodecScratch& scratch, cl_mem raw, int count, int rate, int samples,
              int padded, bool pause, cl_mem voice) {
    auto x = scratch.x.get(), a = scratch.a.get(), b = scratch.b.get(), c = scratch.c.get();
    Run(plan, "pocket_ref_input", Round(padded), 64, raw, c, count, samples, rate, padded);
    if (pause && samples >= 480)
      Run(plan, "pocket_ref_energy", Round(samples / 480), 64, c, a, samples / 480);
    Run(plan, "pocket_ref_shape", 1, 1, a, reference_.get(), samples, int(pause));
    if (pause) Run(plan, "pocket_ref_trim", Round(padded), 64, c, reference_.get(), padded);
    PcmConv(plan, "mimi.encoder.model.0.conv", c, x, padded, 1, 64, 7, -1);
    int rows = padded, channels = 64;
    constexpr std::array<int, 3> strides{4, 5, 6};
    for (int stage = 0; stage < 3; ++stage) {
      const auto block = "mimi.encoder.model." + std::to_string(1 + stage * 3) + ".block.";
      Block(plan, scratch, block, rows, channels, -1);
      BiasElu(plan, x, x, b, rows, channels, channels, -1, 2);
      const int stride = strides[stage];
      rows /= stride;
      const auto conv = "mimi.encoder.model." + std::to_string(3 + stage * 3) + ".conv";
      Conv(plan, scratch, conv, b, a, rows, channels, 2 * stride, stride, -1);
      channels *= 2;
      BiasElu(plan, a, a, x, rows, channels, channels, Offset(conv + ".bias"), 0);
    }
    BiasElu(plan, x, x, b, rows, 512, 512, -1, 2);
    const std::string last = "mimi.encoder.model.11.conv";
    Conv(plan, scratch, last, b, a, rows, 512, 3, 1, -1);
    BiasElu(plan, a, a, x, rows, 512, 512, Offset(last + ".bias"), 0);
    Run(plan, "pocket_clear", 1, 1, scratch.position.get(), 1);
    CodecTransformer(plan, scratch, "encoder", rows, rows);
    Conv(plan, scratch, "mimi.downsample.conv.conv", x, a, rows / 16, 512, 32, 16, -1);
    Run(plan, "pocket_voice", (rows / 16 + 1) * 1024, 64, weights_.get(), a, voice,
        Offset("mimi.voice_projection"), Offset("mimi.voice_bos"), rows / 16);
  }

  void ResetDecoder(Plan& plan) {
    Run(plan, "pocket_clear", 16384, 64, history_.get(), 16384);
    Run(plan, "pocket_clear", 1, 1, decoder_.position.get(), 1);
  }

  void Decode(Plan& plan, int frames) {
    auto& s = decoder_;
    auto x = s.x.get(), a = s.a.get(), b = s.b.get(), c = s.c.get();
    const auto q = s.quant.get(), scale = s.scales.get(), history = history_.get();
    Run(plan, "pocket_latent", frames * 32, 32, weights_.get(), frames_.get(), c,
        Offset("mimi.emb_mean"), Offset("mimi.emb_std"));
    Vector(plan, c, c, q, scale, frames, 32);
    Matrix(plan, "mimi.quantizer.output_proj", q, scale, a, frames);
    Run(plan, "pocket_depth_overlap", frames * 16 * 512, 64, weights_.get(), a, history, x,
        Offset("mimi.upsample.convtr.convtr"), 0, frames);
    Tail(plan, a, (frames - 1) * 512, 0, 512);
    int rows = frames * 16, channels = 512;
    CodecTransformer(plan, s, "decoder", rows, 512);
    Run(plan, "pocket_mimi_advance", 1, 1, s.position.get(), rows);
    const std::string first = "mimi.decoder.model.0.conv";
    Conv(plan, s, first, x, a, rows, channels, 7, 1, 512);
    BiasElu(plan, a, a, x, rows, channels, channels, Offset(first + ".bias"), 0);
    constexpr std::array<int, 3> strides{6, 5, 4};
    constexpr std::array<int, 3> overlap_offsets{3584, 7168, 9216};
    constexpr std::array<int, 3> block_offsets{6656, 8448, 9728};
    for (int stage = 0; stage < 3; ++stage) {
      const auto conv = "mimi.decoder.model." + std::to_string(2 + stage * 3) + ".convtr";
      const int stride = strides[stage], outgoing = channels / 2;
      // SEANet applies ELU before each transpose convolution.
      BiasElu(plan, x, x, b, rows, channels, channels, -1, 2);
      Vector(plan, b, b, q, scale, rows, channels);
      Matrix(plan, conv, q, scale, a, rows);
      Run(plan, "pocket_overlap", Round(rows * stride * outgoing), 64,
          weights_.get(), a, history, x, outgoing, stride, rows, overlap_offsets[stage],
          Offset(conv + ".bias"));
      const int pitch = outgoing * 2 * stride;
      Tail(plan, a, (rows - 1) * pitch, overlap_offsets[stage], pitch);
      rows *= stride;
      channels = outgoing;
      const auto block = "mimi.decoder.model." + std::to_string(3 + stage * 3) + ".block.";
      Block(plan, s, block, rows, channels, block_offsets[stage]);
    }
    BiasElu(plan, x, x, b, rows, 64, 64, -1, 2);
    PcmConv(plan, "mimi.decoder.model.11.conv", b, c, rows, 64, 1, 3, 9856);
    Tail(plan, b, (rows - 2) * 64, 9856, 128);
    Run(plan, "pocket_packet", Round(rows), 64, c, state_.get(), packet_.get(), rows);
  }

  void TimeSchedule(int steps) {
    if (cached_steps_ == steps) return;
    Plan plan(gpu_.platform, gpu_.queue.get());
    schedule_.clear();
    for (int step = 0; step < steps; ++step) {
      schedule_.push_back(Floats(512));
      for (int i = 0; i < 2; ++i) {
        const auto prefix = "head.time_embed." + std::to_string(i);
        Run(plan, "pocket_head_frequency", 256, 64, weights_.get(), head_a_.get(),
            Offset("head.frequency"), float(step + i) / steps);
        HeadVector(plan, head_a_.get(), head_a_.get(), 256);
        HeadMatrix(plan, prefix + ".mlp.0", head_a_.get());
        HeadVector(plan, head_a_.get(), head_a_.get(), 512, 1, Offset(prefix + ".mlp.0.bias"));
        HeadMatrix(plan, prefix + ".mlp.2", head_a_.get());
        Run(plan, "pocket_head_time", 64, 64, weights_.get(), head_a_.get(), schedule_.back().get(),
            Offset(prefix + ".mlp.2.bias"), Offset(prefix + ".alpha"), i);
      }
    }
    plan.Finalize();
    Object<cl_event> event(plan.Enqueue(), gpu_.cl.ReleaseEvent);
    Check(gpu_.cl.Finish(gpu_.queue.get()), "Pocket GPU time schedule");
    cached_steps_ = steps;
  }

  void Head(Plan& plan, cl_mem conditioning, int steps) {
    const auto state = head_x_.get(), projected = head_a_.get(), modulation = modulation_.get();
    for (int i = 0; i < steps; ++i) {
      Run(plan, "pocket_linear", 512, 64, weights_.get(), noise_.get(), state, 32, 512,
          Offset("head.input_proj"), Offset("head.input_proj.bias"), 1);
      HeadVector(plan, conditioning, projected, 1024);
      HeadMatrix(plan, "head.cond_embed", projected);
      // Keep the quantized conditioner for all seven modulation matrices.
      Run(plan, "pocket_vector", 64, 64, weights_.get(), projected, schedule_[i].get(), projected,
          condition_.get(), condition_scale_.get(), 512, 512, 2, Offset("head.cond_embed.bias"),
          -1, -1, -1, 1.e-6f);
      for (int block = 0; block <= 6; ++block) {
        const bool last = block == 6;
        const auto prefix = last ? "head.final_layer" : "head.res_blocks." + std::to_string(block);
        const auto ada = prefix + ".adaLN_modulation.1";
        StepMatrix(plan, ada, condition_.get(), condition_scale_.get(), modulation);
        if (last) {
          NormalizeFinal(plan, state, modulation, projected, Offset(ada + ".bias"));
          Run(plan, "pocket_linear", 32, 32, weights_.get(), projected, modulation, 512, 32,
              Offset(prefix + ".linear"), Offset(prefix + ".linear.bias"), 1);
          Run(plan, "pocket_integrate", 32, 32, noise_.get(), modulation, 1.f / steps);
          break;
        }
        HeadVector(plan, state, modulation, 512, 5, -1, Offset(prefix + ".in_ln.weight"),
                   Offset(prefix + ".in_ln.bias"), Offset(ada + ".bias"));
        HeadMatrix(plan, prefix + ".mlp.0", projected);
        HeadVector(plan, projected, projected, 512, 1, Offset(prefix + ".mlp.0.bias"));
        HeadMatrix(plan, prefix + ".mlp.2", projected);
        Run(plan, "pocket_residual", 512, 64, weights_.get(), projected, modulation, state, 512,
            512, Offset(prefix + ".mlp.2.bias"), Offset(ada + ".bias"), -1);
      }
    }
  }

 private:
  Mem Floats(size_t count) { return gpu_.MakeDeviceBuffer(count * sizeof(float)); }
  Mem LoadWeights(const std::string& path) {
    const transai::aot::Mapping data(path);
    bytes_ = data.size();
    return gpu_.MakeDeviceBuffer(data.size(), data.data());
  }
  const nlohmann::json& Tensor(const std::string& name) const { return data_.at("tensors").at(name); }
  int Offset(const std::string& name) const {
    const auto& tensor = Tensor(name);
    const auto offset = tensor.at("offset").get<size_t>(), bytes = tensor.at("bytes").get<size_t>();
    Require(offset % 64 == 0 && offset <= INT32_MAX && offset <= bytes_ && bytes <= bytes_ - offset,
                  "Invalid resident Pocket offset " + name);
    return int(offset);
  }
  cl_kernel Kernel(const char* name) {
    auto found = kernels_.find(name);
    if (found == kernels_.end())
      found = kernels_.emplace(name, gpu_.MakeKernel(program_, name)).first;
    return found->second.get();
  }
  void Matrix(Plan& plan, const std::string& name, cl_mem q, cl_mem scale, cl_mem out, int rows) {
    const int width = Tensor(name).at("width"), columns = Tensor(name).at("columns");
    Run2(plan, "flow_batch_mmul", {size_t(columns), (size_t(rows) + 15) / 16}, {16, 1},
         weights_.get(), q, scale, out, Offset(name), Offset(name + ".scale"), width, columns, rows);
  }
  void StepMatrix(Plan& plan, const std::string& name, cl_mem q, cl_mem scale, cl_mem out) {
    const int width = Tensor(name).at("width"), columns = Tensor(name).at("columns");
    Run(plan, "flow_step_mmul", 2 * columns, 32, weights_.get(), q, scale, out,
        Offset(name), Offset(name + ".scale"), width);
  }
  void Vector(Plan& plan, cl_mem input, cl_mem aux, cl_mem q, cl_mem scale, int rows, int width,
              int mode = 0, int bias = -1, int gamma = -1, int delta = -1, int ada_bias = -1,
              float eps = 1.e-5f) {
    Run(plan, "pocket_vector", rows * 64, 64, weights_.get(), input, aux, input, q, scale, width,
        int(Round(width, 16)), mode, bias, gamma, delta, ada_bias, eps);
  }
  void HeadVector(Plan& plan, cl_mem in, cl_mem aux, int width, int mode = 0,
                  int bias = -1, int gamma = -1, int delta = -1, int ada_bias = -1) {
    Vector(plan, in, aux, head_q_.get(), head_scale_.get(), 1, width,
           mode, bias, gamma, delta, ada_bias, 1.e-6f);
  }
  void HeadMatrix(Plan& plan, const std::string& name, cl_mem out) {
    StepMatrix(plan, name, head_q_.get(), head_scale_.get(), out);
  }
  void NormalizeFinal(Plan& plan, cl_mem state, cl_mem modulation, cl_mem out, int bias) {
    Run(plan, "pocket_final_norm", 64, 64, weights_.get(), state, modulation, out, bias);
  }
  void BiasElu(Plan& plan, cl_mem in, cl_mem skip, cl_mem out, int rows, int width, int pitch,
               int bias, int mode) {
    Run(plan, "pocket_bias_elu", Round(rows * width), 64, weights_.get(), in, skip, out,
        width, pitch, rows, bias, mode);
  }
  void Tail(Plan& plan, cl_mem src, int offset, int target, int count) {
    Run(plan, "pocket_tail", Round(count), 64, src, history_.get(), offset, target, count);
  }
  void Conv(Plan& plan, CodecScratch& s, const std::string& name, cl_mem input, cl_mem output,
            int rows, int channels, int taps, int stride, int carry) {
    int width = Tensor(name).at("width");
    Run(plan, "pocket_patch", rows * 64, 64, input, history_.get(), s.quant.get(), s.scales.get(),
        channels, taps, stride, width, carry);
    if (carry >= 0 && taps > stride) {
      const int count = (taps - stride) * channels;
      Tail(plan, input, rows * stride * channels - count, carry, count);
    }
    Matrix(plan, name, s.quant.get(), s.scales.get(), output, rows);
  }
  void PcmConv(Plan& plan, const std::string& name, cl_mem input, cl_mem output,
               int rows, int cin, int cout, int taps, int carry) {
    Run(plan, "pocket_pcm_conv", Round(rows * cout), 64, weights_.get(), input, history_.get(), output,
        rows, cin, cout, taps, Offset(name), Offset(name + ".bias"), carry);
  }
  void Block(Plan& plan, CodecScratch& s, const std::string& prefix, int rows, int channels, int carry) {
    auto x = s.x.get(), a = s.a.get(), b = s.b.get(), c = s.c.get();
    BiasElu(plan, x, x, b, rows, channels, channels, -1, 2);
    Conv(plan, s, prefix + "1.conv", b, a, rows, channels, 3, 1, carry);
    BiasElu(plan, a, a, b, rows, channels / 2, channels / 2, Offset(prefix + "1.conv.bias"), 2);
    Conv(plan, s, prefix + "3.conv", b, c, rows, channels / 2, 1, 1, -1);
    BiasElu(plan, c, x, x, rows, channels, channels, Offset(prefix + "3.conv.bias"), 1);
  }
  void CodecTransformer(Plan& plan, CodecScratch& s, const char* mode, int rows, int slots) {
    const auto x = s.x.get(), a = s.a.get(), b = s.b.get(), c = s.c.get();
    const auto q = s.quant.get(), scale = s.scales.get(), pos = s.position.get();
    for (int layer = 0; layer < 2; ++layer) {
      const auto prefix = std::string("mimi.") + mode + "_transformer.transformer.layers." +
                          std::to_string(layer) + ".";
      auto norm = [&](const char* name) {
        Vector(plan, x, x, q, scale, rows, 512, 4, -1, Offset(prefix + name + ".weight"),
               Offset(prefix + name + ".bias"));
      };
      auto add = [&](const char* name) {
        Run(plan, "pocket_residual", rows * 512, 64, weights_.get(), a, a, x, 512, rows * 512,
            -1, -1, Offset(prefix + name));
      };
      norm("norm1");
      Matrix(plan, prefix + "self_attn.in_proj", q, scale, a, rows);
      const std::array<size_t, 2> grid{size_t(rows) * 64, 8};
      Run2(plan, "pocket_mimi_rope", grid, {64, 1}, a, b, s.keys.get(), s.values.get(), pos, layer, slots);
      Run2(plan, "pocket_mimi_attend", grid, {64, 1}, b, s.keys.get(), s.values.get(), c, pos, layer, slots);
      Vector(plan, c, c, q, scale, rows, 512);
      Matrix(plan, prefix + "self_attn.out_proj", q, scale, a, rows);
      add("layer_scale_1.scale");
      norm("norm2");
      Matrix(plan, prefix + "linear1", q, scale, a, rows);
      Vector(plan, a, a, q, scale, rows, 2048, 3);
      Matrix(plan, prefix + "linear2", q, scale, a, rows);
      add("layer_scale_2.scale");
    }
  }

  Device& gpu_;
  nlohmann::json data_;
  size_t bytes_ = 0;
  Object<cl_program> program_;
  Mem weights_;
  CodecScratch decoder_;
  Mem history_, head_a_, head_x_, modulation_, head_q_, head_scale_, condition_, condition_scale_;
  Mem noise_, frames_, rng_, state_, reference_;
  Mem ids_, packet_;
  std::vector<Mem> schedule_;
  int cached_steps_ = 0;
  std::unordered_map<std::string, Object<cl_kernel>> kernels_;
};

}  // namespace sherpa_onnx::pocket
