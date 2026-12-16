#include "pocket-g720.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>

#include "sentencepiece_processor.h"
#include "sherpa-onnx/csrc/pocket-tts-aot.h"
#include "sherpa-onnx/csrc/voice-reference.h"
#include "resident_stages.h"

namespace sherpa_onnx {
namespace {

using namespace ::moss::gpu;
using pocket::Clock;
using pocket::ElapsedSeconds;
using pocket::Require;
using CommandBuffer = transai::opencl::CommandBuffer;
constexpr int kHidden = 1024;
constexpr int kCapacity = 1024;
constexpr int kPrefillRows = 384;
constexpr int kLayers = 6;

class MaliFlowMain {
 public:
  MaliFlowMain(const transai::aot::File& aot, const std::string& model, const std::string& prefix)
      : data_(LoadPlan(aot.Text(prefix + "flow_plan.json"))),
        device_(true), program_(device_.Program(model, "pocket-flow.clbin")),
        weights_(Weights(model + "/" + prefix + "flow_weights.bin")),
        residual_(Buffer(kPrefillRows * kHidden)), qkv_(Buffer(kPrefillRows * kHidden * 3)),
        query_(Buffer(kPrefillRows * kHidden)), projection_(Buffer(kPrefillRows * kHidden * 4)),
        down_(Buffer(kPrefillRows * kHidden)),
        packed_(device_.MakeDeviceBuffer(kPrefillRows * kHidden * 4)), scale_(Buffer(kPrefillRows)),
        keys_(device_.MakeDeviceBuffer(kLayers * kCapacity * kHidden * sizeof(uint16_t))),
        values_(device_.MakeDeviceBuffer(kLayers * kCapacity * kHidden * sizeof(uint16_t))),
        input_(device_.MakeDeviceBuffer(33 * sizeof(float))),
        output_(device_.MakeDeviceBuffer((kHidden + 1) * sizeof(float))),
        embed_(Kernel("latent_embedding")), quant_(Kernel("flow_quant")), rope_(Kernel("flow_rope")),
        attention_(Kernel("flow_attention")), step_mmul_(Kernel("flow_step_mmul")),
        batch_mmul_(Kernel("flow_batch_mmul")), final_(Kernel("flow_output")) {}

  Device& Gpu() { return device_; }
  cl_mem Residual() const { return residual_.get(); }
  cl_mem Input() const { return input_.get(); }
  cl_mem Output() const { return output_.get(); }
  void PrefillOnDevice(CommandBuffer& plan, int rows) {
    if (rows < 1 || rows > kPrefillRows)
      throw std::runtime_error("Invalid Pocket G720 prefill length");
    Transform(plan, rows, false);
  }

  // The input buffer holds 32 latent floats followed by the KV position.
  void RecordStep(CommandBuffer& plan) {
    Dispatch(plan, embed_, {kHidden, 1}, {64, 1}, weights_.get(), input_.get(),
             residual_.get(), Offset("input_linear.weight", kHidden * 32 * 4), Offset("bos_emb", 32 * 4));
    Transform(plan, 1, true);
    Dispatch(plan, final_, {64, 1}, {64, 1}, weights_.get(), residual_.get(), down_.get(), output_.get(),
             Offset("out_norm.weight", kHidden * 4), Offset("out_norm.bias", kHidden * 4),
             Offset("out_eos.weight", kHidden * 4), Offset("out_eos.bias", 4));
  }

 private:
  static nlohmann::json LoadPlan(const std::string& text) {
    auto plan = nlohmann::json::parse(text);
    Require(plan.at("version") == 1 && plan.at("step_w4") == "none",
            "Pocket GPU v1 requires a W8A8 FlowLM plan");
    return plan;
  }

  Mem Buffer(int elements) const { return device_.MakeDeviceBuffer(elements * sizeof(float)); }

  Mem Weights(const std::string& path) {
    const transai::aot::Mapping bytes(path);
    weight_size_ = bytes.size();
    return device_.MakeDeviceBuffer(bytes.size(), bytes.data());
  }

  cl_int Offset(const std::string& name, size_t bytes) const {
    const auto offset = data_.at("offsets").at(name).get<int64_t>();
    if (offset < 0 || offset % 64 != 0 || offset > INT32_MAX ||
        static_cast<size_t>(offset) > weight_size_ || bytes > weight_size_ - offset)
      throw std::runtime_error("Invalid Pocket G720 weight offset " + name);
    return static_cast<cl_int>(offset);
  }

  Object<cl_kernel> Kernel(const char* name) const { return device_.MakeKernel(program_, name); }

  template <class... Args>
  void Dispatch(CommandBuffer& plan, const Object<cl_kernel>& kernel, std::array<size_t, 2> global,
                std::array<size_t, 2> local, const Args&... args) {
    device_.Record2D(plan, kernel.get(), global, local, args...);
  }

  void Transform(CommandBuffer& plan, int rows, bool decoding) {
    const auto position = input_.get();
    for (int layer = 0; layer < kLayers; ++layer) {
      const auto prefix = "transformer.layers." + std::to_string(layer) + ".";
      auto quant = [&](const Mem& input, int width, int mode, const std::string& norm = "") {
        const auto gain = norm.empty() ? 0 : Offset(prefix + norm + ".weight", kHidden * 4);
        const auto bias = norm.empty() ? 0 : Offset(prefix + norm + ".bias", kHidden * 4);
        Dispatch(plan, quant_, {size_t(rows) * 64, 1}, {64, 1}, weights_.get(), residual_.get(), input.get(),
                 packed_.get(), scale_.get(), width, mode, gain, bias);
      };
      auto multiply = [&](const std::string& name, const Mem& output, int width, int columns) {
        const auto weight = prefix + name + ".weight";
        const auto w = Offset(weight, width * columns);
        const auto s = Offset(weight + ".scale", columns * 4);
        if (decoding) {
          Dispatch(plan, step_mmul_, {columns / 16 * kStepGroup, 1}, {kStepGroup, 1},
                   weights_.get(), packed_.get(), scale_.get(), output.get(), w, s, width);
        } else {
          Dispatch(plan, batch_mmul_, {size_t(columns), size_t((rows + 15) / 16)}, {16, 1},
                   weights_.get(), packed_.get(), scale_.get(), output.get(), w, s, width, columns, rows);
        }
      };
      quant(down_, kHidden, layer == 0 ? 0 : 2, "norm1");
      multiply("self_attn.in_proj", qkv_, kHidden, 3 * kHidden);
      if (!decoding) {
        Dispatch(plan, rope_, {size_t(rows) * 64, 16}, {64, 1}, qkv_.get(), keys_.get(), values_.get(),
                 query_.get(), position, layer);
        // The last prefill layer only needs to publish K/V for future steps.
        if (layer == kLayers - 1) break;
      }
      Dispatch(plan, attention_, {size_t(rows) * 64, 16}, {64, 1}, decoding ? qkv_.get() : query_.get(),
               keys_.get(), values_.get(), projection_.get(), position, layer, int(decoding));
      quant(projection_, kHidden, 1);
      multiply("self_attn.out_proj", down_, kHidden, kHidden);
      quant(down_, kHidden, 2, "norm2");
      multiply("linear1", projection_, kHidden, 4 * kHidden);
      quant(projection_, 4 * kHidden, 3);
      multiply("linear2", down_, 4 * kHidden, kHidden);
    }
  }

  nlohmann::json data_;
  Device device_;
  static constexpr size_t kStepGroup = 32;
  size_t weight_size_ = 0;
  Object<cl_program> program_;
  Mem weights_, residual_, qkv_, query_, projection_, down_, packed_, scale_, keys_, values_, input_, output_;
  Object<cl_kernel> embed_, quant_, rope_, attention_, step_mmul_, batch_mmul_, final_;
};

class MaliPocketResident final : public PocketG720Resident {
 public:
  MaliPocketResident(const transai::aot::File& aot, const std::string& model,
                     const std::string& prefix, const std::string& language)
      : flow_(aot, model, prefix), gpu_(flow_.Gpu()), stages_(gpu_, aot, model, prefix),
        settings_(gpu_.MakeDeviceBuffer(16)),
        language_(stages_.Metadata().at("language")) {
    Require(language_ == (language == "en" ? "english_2026-04" : "spanish"),
            "Invalid Pocket GPU language metadata");
    const auto status = tokenizer_.LoadFromSerializedProto(aot.Text(prefix + "tokenizer.model"));
    Require(status.ok(), status.ToString());
    EnsurePlans(1, 7);
  }

  int32_t SampleRate() const override { return 24000; }

  double PrepareReference(const GenerationConfig& config) const override {
    const auto start = Clock::now();
    std::lock_guard<std::mutex> lock(mutex_);
    PrepareLocked(config);
    return ElapsedSeconds(start) * 1000;
  }

  std::vector<uint8_t> PrepareVoiceReference(const GenerationConfig& config, bool export_vector) override {
    std::lock_guard<std::mutex> lock(mutex_);
    voice_reference::Bytes payload;
    PrepareLocked(config, export_vector ? &payload : nullptr);
    return payload;
  }

  void LoadVoiceReference(const std::vector<uint8_t>& payload) override {
    std::array<int32_t, 2> meta{};
    Require(payload.size() > sizeof(meta), "Invalid Pocket GPU voice reference");
    std::memcpy(meta.data(), payload.data(), sizeof(meta));
    const voice_reference::Bytes packed(payload.begin() + sizeof(meta), payload.end());
    const auto values = voice_reference::Unpack<float>(packed);
    const int rows = values.size() / kHidden;
    Require(values.size() % kHidden == 0 && rows >= 2 && rows <= kPrefillRows &&
            meta[0] >= 0 && meta[0] <= 30 * SampleRate() && meta[1] >= 2 && meta[1] <= rows &&
            voice_reference::Finite(values), "Invalid Pocket GPU voice reference embedding");
    std::lock_guard<std::mutex> lock(mutex_);
    auto embeddings = gpu_.MakeBuffer(packed.size(), values.data());
    auto metadata = gpu_.MakeBuffer(sizeof(meta), meta.data());
    gpu_.Copy(embeddings.get(), flow_.Residual(), packed.size());
    gpu_.Copy(metadata.get(), stages_.Reference(), sizeof(meta));
    CommandBuffer plan(gpu_.platform, gpu_.queue.get());
    RecordReferencePrefill(plan, rows);
    plan.Finalize();
    Object<cl_event> event(plan.Enqueue(), gpu_.cl.ReleaseEvent);
    Check(gpu_.cl.Finish(gpu_.queue.get()), "Pocket GPU voice reference import");
    reference_rate_ = 0;
    reference_audio_.clear();
  }

  GeneratedAudio Generate(const std::string& text, const GenerationConfig& config,
                          GeneratedAudioCallback callback) const override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!config.use_prepared_reference) PrepareLocked(config);
    packet_seconds_ = 0;
    packet_count_ = 0;
    const auto chunks = TokenizePocketText(tokenizer_, text, language_);
    const auto batch = Setting(config, "decoder_batch", 7);
    const auto tail = Setting(config, "frames_after_eos", 3);
    const auto seed = Setting(config, "seed", 20261126);
    const auto temp = Setting(config, "temperature", language_ == "spanish" ? .2f : .3f);
    const auto eos = Setting(config, "eos_threshold", -4.f);
    const auto steps = config.num_steps;
    Require(batch >= 1 && batch <= pocket::kPacketFrames && tail >= 1 && tail <= 16 &&
                  steps >= 1 && steps <= 8 && std::isfinite(temp) && temp >= 0.f && std::isfinite(eos),
                  "Invalid resident Pocket generation settings");
    EnsurePlans(steps, batch);
    GeneratedAudio result;
    result.sample_rate = SampleRate();
    std::array<uint32_t, pocket::kSamples * pocket::kPacketFrames + 2> packet;
    bool streaming = true, first_chunk = true;
    for (const auto& chunk : chunks) {
      const std::vector<int32_t> ids(chunk.begin(), chunk.end());
      const int tokens = static_cast<int>(ids.size());
      const int limit = std::min(500, static_cast<int>(std::ceil((tokens / 3. + 2) * 12.5)));
      CommandBuffer start(gpu_.platform, gpu_.queue.get());
      if (first_chunk) stages_.Run(start, "pocket_seed", 1, 1, stages_.Rng(), uint32_t(seed));
      stages_.Run(start, "pocket_prefill_position", 1, 1, flow_.Input(), stages_.Reference(), 1);
      stages_.Text(start, ids, flow_.Residual());
      flow_.PrefillOnDevice(start, tokens);
      stages_.Run(start, "pocket_chunk_begin", 32, 32, flow_.Input(), stages_.State(),
                  stages_.Reference(), settings_.get(), tokens, temp, eos, tail, limit);
      stages_.ResetDecoder(start);
      start.Finalize();
      Object<cl_event> start_event(start.Enqueue(), gpu_.cl.ReleaseEvent);
      bool done = false;
      for (int delivered = 0; !done && streaming;) {
        const int block = result.samples.empty() || limit - delivered < batch ? 1 : batch;
        const auto started = Clock::now();
        auto& plan = block == 1 ? *first_ : *batch_;
        Object<cl_event> event(plan.Enqueue(), gpu_.cl.ReleaseEvent);
        // Only the PCM packet crosses to the host. Its header describes the valid PCM range.
        gpu_.Read(stages_.Packet(), packet.data(), (block * pocket::kSamples + 2) * sizeof(uint32_t));
        packet_seconds_ += ElapsedSeconds(started);
        ++packet_count_;
        const int samples = packet[0];
        done = packet[1] != 0;
        Require(samples >= 0 && samples <= block * pocket::kSamples &&
                      samples % pocket::kSamples == 0 && (done || samples != 0),
                      "Invalid Pocket PCM packet");
        if (samples) {
          const size_t offset = result.samples.size();
          result.samples.resize(offset + samples);
          auto* data = result.samples.data() + offset;
          std::memcpy(data, packet.data() + 2, samples * sizeof(float));
          if (callback) streaming = callback(data, samples, 0.f);
        }
        delivered += samples / pocket::kSamples;
        Require(delivered <= limit, "Invalid Pocket frame count");
      }
      if (!streaming) break;
      first_chunk = false;
    }
    return result;
  }

  nlohmann::json Profile() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    return {{"cpu_model_threads", 0}, {"intermediate_readbacks", 0},
            {"device_only_intermediates", true},
            {"pcm_packets", packet_count_}, {"pcm_packet_seconds", packet_seconds_}};
  }

 private:
  template <class T>
  static T Setting(const GenerationConfig& config, const char* name, T fallback) {
    const auto found = config.extra.find(name);
    if (found == config.extra.end()) return fallback;
    size_t end = 0;
    T value;
    if constexpr (std::is_same_v<T, int>) value = std::stoi(found->second, &end);
    else value = std::stof(found->second, &end);
    Require(end == found->second.size(), std::string("Invalid Pocket setting ") + name);
    return value;
  }

  void RecordReferencePrefill(CommandBuffer& plan, int rows) const {
    stages_.Run(plan, "pocket_prefill_position", 1, 1, flow_.Input(), stages_.Reference(), 0);
    flow_.PrefillOnDevice(plan, rows);
  }

  void PrepareLocked(const GenerationConfig& config, voice_reference::Bytes* exported = nullptr) const {
    const auto& audio = config.reference_audio;
    const auto rate = config.reference_sample_rate;
    const bool pause = Setting(config, "reference_pause", 1) != 0;
    Require(rate >= 1000 && rate <= 384000 && !audio.empty() && audio.size() <= size_t(rate) * 30,
                  "Pocket reference must have a valid rate and at most 30 seconds of mono PCM");
    if (!exported && rate == reference_rate_ && pause == reference_pause_ && audio == reference_audio_) return;
    const int count = audio.size();
    const int samples = (int64_t(count) * SampleRate() + rate - 1) / rate;
    const int frames = (samples + pocket::kSamples - 1) / pocket::kSamples + int(pause);
    const int padded = frames * pocket::kSamples;
    pocket::CodecScratch scratch(gpu_, size_t(padded) * 64, size_t(padded) * 192, padded, padded / 120);
    auto raw = gpu_.MakeBuffer(count * sizeof(float), audio.data(),
                               CL_MEM_HOST_NO_ACCESS);
    reference_rate_ = 0;
    CommandBuffer plan(gpu_.platform, gpu_.queue.get());
    stages_.Encode(plan, scratch, raw.get(), count, rate, samples, padded, pause, flow_.Residual());
    if (!exported) RecordReferencePrefill(plan, frames + 1);
    plan.Finalize();
    Object<cl_event> event(plan.Enqueue(), gpu_.cl.ReleaseEvent);
    Check(gpu_.cl.Finish(gpu_.queue.get()), "Pocket GPU reference preparation");
    if (exported) {
      constexpr size_t meta_bytes = 2 * sizeof(int32_t);
      const size_t embedding_bytes = size_t(frames + 1) * kHidden * sizeof(float);
      auto staging = gpu_.MakeBuffer(embedding_bytes);
      exported->resize(meta_bytes + embedding_bytes);
      gpu_.Copy(stages_.Reference(), staging.get(), meta_bytes);
      gpu_.Read(staging, exported->data(), meta_bytes);
      gpu_.Copy(flow_.Residual(), staging.get(), embedding_bytes);
      gpu_.Read(staging, exported->data() + meta_bytes, embedding_bytes);
      return;
    }
    reference_audio_ = audio;
    reference_pause_ = pause;
    reference_rate_ = rate;
  }

  std::unique_ptr<CommandBuffer> MakePlan(int frames, int steps) const {
    auto plan = std::make_unique<CommandBuffer>(gpu_.platform, gpu_.queue.get());
    stages_.Run(*plan, "pocket_block_begin", 1, 1, stages_.State());
    stages_.Run(*plan, "pocket_clear", frames * 32, 32, stages_.Frames(), frames * 32);
    for (int i = 0; i < frames; ++i) {
      flow_.RecordStep(*plan);
      stages_.Run(*plan, "pocket_random", 1, 1, stages_.Rng(), flow_.Output(), stages_.Noise(),
                  stages_.State(), settings_.get());
      stages_.Head(*plan, flow_.Output(), steps);
      stages_.Run(*plan, "pocket_commit", 32, 32, flow_.Input(), stages_.Noise(), stages_.Frames(),
                  stages_.State());
      stages_.Run(*plan, "pocket_next", 1, 1, flow_.Input(), stages_.State(), settings_.get());
    }
    stages_.Decode(*plan, frames);
    plan->Finalize();
    return plan;
  }

  void EnsurePlans(int steps, int batch) const {
    if (steps == steps_ && batch == batch_frames_) return;
    steps_ = 0;
    first_.reset();
    batch_.reset();
    stages_.TimeSchedule(steps);
    first_ = MakePlan(1, steps);
    batch_ = MakePlan(batch, steps);
    steps_ = steps;
    batch_frames_ = batch;
  }

  mutable MaliFlowMain flow_;
  Device& gpu_;
  mutable pocket::ResidentStages stages_;
  Mem settings_;
  std::string language_;
  sentencepiece::SentencePieceProcessor tokenizer_;
  mutable std::mutex mutex_;
  mutable int reference_rate_ = 0;
  mutable bool reference_pause_ = false;
  mutable std::vector<float> reference_audio_;
  mutable int steps_ = 0, batch_frames_ = 0, packet_count_ = 0;
  mutable double packet_seconds_ = 0;
  mutable std::unique_ptr<CommandBuffer> first_, batch_;
};

}  // namespace

std::unique_ptr<PocketG720Resident> CreatePocketG720Resident(
    const std::string& model, const std::string& language) {
  if (language != "en" && language != "es")
    throw std::invalid_argument("Pocket language must be en or es");
  const auto file = transai::aot::File::Open(model);
  const auto& manifest = file->manifest();
  if (manifest.at("architecture").at("family") != "pocket-tts" ||
      manifest.at("aot").at("provider") != "MaliG720")
    throw std::invalid_argument("Expected a Pocket MaliG720 AOT");
  return std::make_unique<MaliPocketResident>(*file, model, "tts/" + language + "-", language);
}

}  // namespace sherpa_onnx
