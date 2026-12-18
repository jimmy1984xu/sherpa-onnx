#pragma once
#include "resident_codec.h"
#include "resident_global.h"
#include "resident_sampler.h"

#include "nlohmann/json.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <utility>

namespace moss::gpu {

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using PcmCallback = std::function<bool(const float*, size_t)>;

inline Json ReadModel(const std::string& root) {
  return Json::parse(transai::aot::File::Open(root)->Text("tts/moss.json"));
}

inline void ValidateWeights(const std::string& root, const std::string& name,
                            size_t size) {
  const auto file = transai::aot::File::Open(root);
  const auto plan = Json::parse(file->Text("tts/" + name + ".json"));
  if (size != plan.at("weights_bytes").get<size_t>())
    throw std::runtime_error("Invalid MOSS " + name + " weight length");
}

inline double Milliseconds(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Audio {
  std::vector<float> pcm;
  double first_ms = -1;
  double total_ms = 0;
  bool stopped = false;
};

class AndroidAudioHint {
 public:
  AndroidAudioHint() : library_(dlopen("libandroid.so", RTLD_LOCAL | RTLD_NOW)) {
    if (!library_) return;
    const auto manager = Symbol<void*(*)()>("APerformanceHint_getManager");
    const auto create = Symbol<void*(*)(void*, const int32_t*, size_t, int64_t)>("APerformanceHint_createSession");
    report_ = Symbol<int(*)(void*, int64_t)>("APerformanceHint_reportActualWorkDuration");
    close_ = Symbol<void(*)(void*)>("APerformanceHint_closeSession");
    if (!(manager && create && report_ && close_)) return;
    void* owner = manager();
    if (!owner) return;
    const int32_t thread = static_cast<int32_t>(gettid());
    session_ = create(owner, &thread, 1, 128000000);
    std::cerr << "MOSS_ADPF session=" << (session_ != nullptr) << "\n";
  }
  ~AndroidAudioHint() {
    if (session_) {
      close_(session_);
      std::cerr << "MOSS_ADPF reports=" << reports_ << " errors=" << failures_ << "\n";
    }
    if (library_) dlclose(library_);
  }
  AndroidAudioHint(const AndroidAudioHint&) = delete;
  AndroidAudioHint& operator=(const AndroidAudioHint&) = delete;
  void Report(int64_t ns) {
    if (!session_ || ns <= 0) return;
    ++reports_;
    if (report_(session_, ns) != 0) ++failures_;
  }
 private:
  template <class F> F Symbol(const char* name) { return reinterpret_cast<F>(dlsym(library_, name)); }
  void* library_;
  void* session_ = nullptr;
  int (*report_)(void*, int64_t) = nullptr;
  void (*close_)(void*) = nullptr;
  size_t reports_ = 0, failures_ = 0;
};

class MossG720 {
 public:
  static constexpr int kRate = 48000;
  static constexpr int kFrameSamples = ResidentCodec::kSamples;
  static constexpr int kMaxReferenceFrames = 200;
  static constexpr int kMaxPrompt = 512;
  static constexpr int kPcmBlock = 8;

  explicit MossG720(const std::string& root)
      : manifest_(ReadModel(root)),
        device_(manifest_.at("protect_device_buffers"), Device::Scheduling::MossStreaming),
        control_(device_.Program(root, "control.clbin")),
        prompts_(device_.MakeBuffer(kMaxPrompt * 17 * sizeof(int32_t))),
        reference_codes_(device_.MakeDeviceBuffer(kMaxReferenceFrames * 16 * sizeof(int32_t))),
        waveform_(device_.MakeBuffer(size_t(kMaxReferenceFrames) * kFrameSamples * 2 * sizeof(float))),
        hidden_(device_.MakeDeviceBuffer(768 * sizeof(float))),
        seen_(device_.MakeDeviceBuffer(16 * 1024 * sizeof(int32_t))),
        random_(device_.MakeDeviceBuffer(17 * sizeof(float))),
        frame_(device_.MakeDeviceBuffer(17 * sizeof(int32_t))),
        rng_(device_.MakeDeviceBuffer(625 * sizeof(uint32_t))),
        state_(device_.MakeDeviceBuffer(3 * sizeof(int32_t))),
        pcm_(device_.MakeDeviceBuffer(kPcmBlock * kFrameSamples * 2 * sizeof(float))),
        codes_(device_.MakeDeviceBuffer(kPcmBlock * kCodebooks * sizeof(int32_t))),
        packet_(device_.MakeBuffer((kPcmBlock * kFrameSamples * 2 + 2) * sizeof(uint32_t))),
        exact_codebooks_(manifest_.at("exact_codebooks")),
        tail_passes_(manifest_.at("tail_passes")),
        hold_tail_(manifest_.at("hold_tail")),
        skip_finished_(manifest_.at("skip_finished")) {
    reference_cap_ = manifest_.at("reference_frame_cap");
    if (reference_cap_ < 1 || reference_cap_ > kMaxReferenceFrames)
      throw std::invalid_argument("invalid MOSS reference frame limit");
    generation_chunk_frames_ = manifest_.at("generation_chunk_frames");
    if (generation_chunk_frames_ < 1 || generation_chunk_frames_ > kPcmBlock)
      throw std::invalid_argument("invalid MOSS generation chunk capacity");
    if (manifest_.at("pcm_block_frames") != kPcmBlock ||
        manifest_.at("pcm_queue_depth") != 1 ||
        manifest_.at("hold_tail_blocks") != 1 ||
        manifest_.at("tail_refresh_frames") != kPcmBlock)
      throw std::invalid_argument("invalid MOSS single-queue PCM plan");
    if (exact_codebooks_ < 0 || exact_codebooks_ > kCodebooks ||
        tail_passes_ < 0 || tail_passes_ > 4 || (exact_codebooks_ == 0 && (!hold_tail_ || tail_passes_ == 0)))
      throw std::invalid_argument("invalid active or sequential codebook count");
    if (!hold_tail_ || exact_codebooks_ == kCodebooks)
      throw std::invalid_argument("invalid MOSS held codebook plan");
    const auto& settings = manifest_.at("tts");
    if (settings.at("n_vq") != 16 || settings.at("audio_pad_token_id") != 1024 ||
        settings.at("audio_assistant_slot_token_id") != 9) throw std::runtime_error("invalid MOSS model manifest");
    max_frames_ = manifest_.at("generation").at("max_new_frames");
    if (max_frames_ < 1 || kMaxPrompt + max_frames_ + kPcmBlock > ResidentGlobal::kCapacity)
      throw std::invalid_argument("invalid MOSS frame limit");
    const transai::aot::Mapping global_weights(root + "/tts/global.bin");
    ValidateWeights(root, "global", global_weights.size());
    const ResidentGlobal::Tuning global_tuning{
        manifest_.at("global_w4_from"), manifest_.at("grouped_ffn_from"),
        manifest_.at("grouped_down_w4"), manifest_.at("fused_global_attention")};
    global_ = std::make_unique<ResidentGlobal>(
        device_, global_weights, root, kMaxPrompt, global_tuning);

    const transai::aot::Mapping codec_weights(root + "/tts/codec.bin");
    ValidateWeights(root, "codec", codec_weights.size());
    codec_ = std::make_unique<ResidentCodec>(device_, codec_weights, root,
        kPcmBlock, kMaxReferenceFrames,
        manifest_.at("codec_encode_mmul"), manifest_.at("codec_decode_ffn_drop"));

    const transai::aot::Mapping sampler_weights(root + "/tts/sampler.bin");
    ValidateWeights(root, "sampler", sampler_weights.size());
    if (sampler_weights.size() != WEIGHT_BYTES) throw std::runtime_error("invalid MOSS sampler weights");
    const ResidentSampler::Tuning sampler_tuning{
        manifest_.at("tail_four_row_mmul"), manifest_.at("tail_split_k"),
        manifest_.at("pair_opening_heads"), skip_finished_};
    sampler_ = std::make_unique<ResidentSampler>(device_, sampler_weights, root,
        hidden_.get(), seen_.get(), random_.get(), frame_.get(), sampler_tuning);
  }

  double PrepareReference(const float* planar, size_t samples,
                          std::vector<int32_t>* exported_codes = nullptr) {
    reference_rows_ = 0;
    if (!planar || samples < kFrameSamples || samples > size_t(kMaxReferenceFrames) * kFrameSamples)
      throw std::invalid_argument("MOSS requires 80 ms to 16 s of 48 kHz reference audio");
    const auto start = Clock::now();
    const auto available = samples;
    samples = std::min(samples, size_t(reference_cap_) * kFrameSamples);
    const int frames = samples / kFrameSamples;
    int code_start;
    auto prefix = ReferencePrompt(frames, code_start);
    const int rows = prefix.size() / 17;
    if (rows >= kMaxPrompt) throw std::invalid_argument("MOSS speaker prompt exceeds capacity");

    if (samples < available) {
      reference_upload_.resize(samples * 2);
      std::copy_n(planar, samples, reference_upload_.data());
      std::copy_n(planar + available, samples, reference_upload_.data() + samples);
      planar = reference_upload_.data();
    }
    device_.Write(waveform_, planar, samples * 2 * sizeof(float));
    device_.Write(prompts_, prefix.data(), prefix.size() * sizeof(int32_t));
    codec_->Reset();
    global_->Reset();
    if (reference_plan_samples_ != samples) {
      auto encode = Plan();
      codec_->RecordEncode(*encode, waveform_.get(), reference_codes_.get(), samples, kCodebooks);
      auto scatter = device_.MakeKernel(control_, "moss_prompt_codes");
      device_.Record(*encode, scatter.get(), frames * 16, 16, prompts_.get(), reference_codes_.get(), code_start, kCodebooks);
      global_->Record(*encode, prompts_.get(), hidden_.get(), rows, false);
      encode->Finalize();
      reference_encode_ = std::move(encode);
      reference_plan_samples_ = samples;
    }
    Wait(*reference_encode_);

    if (exported_codes) {
      device_.Read(prompts_, prefix.data(), prefix.size() * sizeof(int32_t));
      exported_codes->clear();
      exported_codes->reserve(frames * kCodebooks);
      for (int frame = 0; frame < frames; ++frame) {
        const auto first = prefix.begin() + (code_start + frame) * 17 + 1;
        exported_codes->insert(exported_codes->end(), first, first + kCodebooks);
      }
    }
    reference_rows_ = rows;
    return Milliseconds(start);
  }

  void LoadReference(const std::vector<int32_t>& codes) {
    if (codes.empty() || codes.size() % kCodebooks ||
        codes.size() > size_t(reference_cap_) * kCodebooks ||
        !std::all_of(codes.begin(), codes.end(), [](int32_t code) { return code >= 0 && code < 1024; }))
      throw std::invalid_argument("Invalid MOSS GPU voice reference codes");
    const int frames = codes.size() / kCodebooks;
    int code_start;
    auto prefix = ReferencePrompt(frames, code_start);
    for (int frame = 0; frame < frames; ++frame)
      std::copy_n(codes.begin() + frame * kCodebooks, kCodebooks,
                  prefix.begin() + (code_start + frame) * 17 + 1);
    reference_rows_ = 0;
    device_.Write(prompts_, prefix.data(), prefix.size() * sizeof(int32_t));
    codec_->Reset();
    global_->Reset();
    const int rows = prefix.size() / 17;
    auto plan = Plan();
    global_->Record(*plan, prompts_.get(), hidden_.get(), rows, false);
    plan->Finalize();
    Wait(*plan);
    reference_rows_ = rows;
  }

  Audio Generate(const std::vector<std::vector<int32_t>>& chunks, const std::vector<int32_t>& pauses,
                 uint32_t seed, int window, const PcmCallback& callback = {}) {
    if (!reference_rows_ || chunks.empty() || chunks.size() - 1 > pauses.size())
      throw std::invalid_argument("MOSS requires prepared reference and nonempty text chunks");
    const auto start = Clock::now();
    auto seed_kernel = device_.MakeKernel(control_, "moss_seed");
    auto seed_plan = Plan();
    device_.Record(*seed_plan, seed_kernel.get(), 1, 1, rng_.get(), seed);
    seed_plan->Finalize();
    Wait(*seed_plan);
    const auto& plans = Plans(window);
    Audio result;
    for (size_t i = 0; i < chunks.size() && !result.stopped; ++i) {
      if (chunks[i].empty()) throw std::invalid_argument("empty MOSS text chunk");
      if (i > 0) {
        if (pauses[i - 1] < 0 || pauses[i - 1] > kRate * 10) throw std::invalid_argument("invalid pause");
        const size_t old = result.pcm.size();
        result.pcm.resize(old + 2 * pauses[i - 1]);
        if (callback && pauses[i - 1] && !callback(result.pcm.data() + old, pauses[i - 1])) {
          result.stopped = true;
          break;
        }
      }
      global_->Reset(reference_rows_);
      codec_->Reset();
      std::vector<int32_t> text;
      Append(text, chunks[i]);
      Append(text, manifest_.at("templates").at("assistant_prompt_prefix_token_ids"));
      Append(text, {manifest_.at("tts").at("audio_start_token_id")});
      const int rows = text.size() / 17;
      if (reference_rows_ + rows > kMaxPrompt)
        throw std::invalid_argument("MOSS text and speaker prompt exceed capacity");
      device_.Write(prompts_, text.data(), text.size() * sizeof(int32_t));
      TextPrefill(rows).Enqueue(false);

      std::vector<uint32_t> first_packet(kFrameSamples * 2 + 2);
      RecoverPacket(plans.first, first_packet, 1, start, callback, result);
      if (!ended_ && !result.stopped)
        RecoverBlocks(plans.next, start, callback, result);
    }
    result.total_ms = Milliseconds(start);
    if (result.pcm.empty()) throw std::runtime_error("MOSS emitted no audio");
    return result;
  }

  int CodecWindow() const { return manifest_.at("pcm_window"); }

 private:
  using CommandBuffer = transai::opencl::CommandBuffer;
  struct BlockPlan {
    std::unique_ptr<CommandBuffer> generation;
    std::vector<std::unique_ptr<CommandBuffer>> generation_prefix;
  };
  struct BlockPlans {
    BlockPlan first;
    BlockPlan next;
  };

  std::vector<int32_t> ReferencePrompt(int frames, int& code_start) const {
    const auto& settings = manifest_.at("tts");
    std::vector<int32_t> prefix;
    Append(prefix, manifest_.at("templates").at("user_prompt_prefix_token_ids"));
    Append(prefix, {settings.at("audio_start_token_id")});
    code_start = prefix.size() / 17;
    for (int i = 0; i < frames; ++i) Append(prefix, {settings.at("audio_user_slot_token_id")});
    Append(prefix, {settings.at("audio_end_token_id")});
    Append(prefix, manifest_.at("templates").at("user_prompt_after_reference_token_ids"));
    if (prefix.size() / 17 >= kMaxPrompt)
      throw std::invalid_argument("MOSS speaker prompt exceeds capacity");
    return prefix;
  }

  static void Append(std::vector<int32_t>& rows, const std::vector<int32_t>& tokens) {
    for (auto token : tokens) {
      if (token < 0 || token >= 16384) throw std::invalid_argument("invalid MOSS text identifier");
      rows.push_back(token);
      rows.insert(rows.end(), 16, 1024);
    }
  }

  std::unique_ptr<CommandBuffer> Plan() {
    return std::make_unique<CommandBuffer>(device_.platform, device_.queue.get());
  }

  Object<cl_event> Enqueue(CommandBuffer& plan) {
    return Object<cl_event>(plan.Enqueue(), device_.cl.ReleaseEvent);
  }

  void Wait(CommandBuffer& plan) {
    const auto event = Enqueue(plan);
    auto raw = event.get();
    Check(device_.cl.WaitForEvents(1, &raw), "GPU completion");
  }

  CommandBuffer& TextPrefill(int rows) {
    const auto previous = text_prefills_.find(rows);
    if (previous != text_prefills_.end()) return *previous->second;
    auto plan = Plan();
    auto reset = device_.MakeKernel(control_, "moss_reset");
    device_.Record(*plan, reset.get(), 16 * 1024, 64, seen_.get(), state_.get());
    global_->Record(*plan, prompts_.get(), hidden_.get(), rows, false);
    plan->Finalize();
    if (text_prefills_.size() >= 16) text_prefills_.erase(text_prefills_.begin());
    return *text_prefills_.emplace(rows, std::move(plan)).first->second;
  }

  const BlockPlans& Plans(int window) {
    if (window == plan_window_) return blocks_;
    blocks_ = {BuildBlock(1, true, window), BuildBlock(kPcmBlock, false, window)};
    plan_window_ = window;
    return blocks_;
  }

  BlockPlan BuildBlock(int frames, bool first, int window) {
    cl_mem codes = codes_.get();
    auto plan = Plan();
    std::vector<std::unique_ptr<CommandBuffer>> generation_prefix;
    auto begin = device_.MakeKernel(control_, "moss_begin");
    auto random = device_.MakeKernel(control_, "moss_random");
    auto accept = device_.MakeKernel(control_, "moss_accept");
    auto packet = device_.MakeKernel(control_, "moss_packet");
    device_.Record(*plan, begin.get(), frames * 16, 16, codes, state_.get());
    for (int i = 0; i < frames; ++i) {
      if (i > 0 && i % generation_chunk_frames_ == 0) {
        plan->Finalize();
        generation_prefix.push_back(std::move(plan));
        plan = Plan();
      }
      if (!first)
        global_->Record(*plan, frame_.get(), hidden_.get(), 1, true,
                        skip_finished_ ? state_.get() : nullptr);
      device_.Record(*plan, random.get(), 1, 1, rng_.get(), random_.get(), state_.get());
      const bool use_held_codes = !first && i != 0;
      const int sequential = !use_held_codes ? kCodebooks : exact_codebooks_;
      sampler_->RecordInto(*plan, kCodebooks, sequential, tail_passes_, use_held_codes);
      device_.Record(*plan, accept.get(), 1, 1, frame_.get(), codes, seen_.get(), state_.get(), max_frames_, kCodebooks);
    }
    codec_->RecordDecode(*plan, codes, pcm_.get(), frames, 0, window, kCodebooks);
    device_.Record(*plan, packet.get(), frames * kFrameSamples * 2, 64,
                   pcm_.get(), state_.get(), packet_.get(), 0, 0);
    plan->Finalize();
    return {std::move(plan), std::move(generation_prefix)};
  }

  void RecoverPacket(const BlockPlan& plan, std::vector<uint32_t>& packet,
                     int capacity, Clock::time_point start,
                     const PcmCallback& callback, Audio& result) {
    const auto block_start = Clock::now();
    for (const auto& prefix : plan.generation_prefix) prefix->Enqueue(false);
    plan.generation->Enqueue(false);
    device_.Read(packet_, packet.data(), packet.size() * sizeof(uint32_t));
    if (capacity == kPcmBlock)
      hint_.Report(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - block_start).count());
    DeliverPacket(packet, capacity, start, callback, result);
  }

  void RecoverBlocks(const BlockPlan& plan, Clock::time_point start,
                     const PcmCallback& callback, Audio& result) {
    std::vector<uint32_t> packet(kPcmBlock * kFrameSamples * 2 + 2);
    while (!ended_ && !result.stopped)
      RecoverPacket(plan, packet, kPcmBlock, start, callback, result);
  }

  void DeliverPacket(const std::vector<uint32_t>& packet, int capacity, Clock::time_point start,
                     const PcmCallback& callback, Audio& result) {
    const uint32_t count = packet[0];
    ended_ = packet[1] != 0;
    if (count > uint32_t(capacity) || (!count && !ended_))
      throw std::runtime_error("invalid GPU PCM packet");
    if (count) {
      const size_t old_size = result.pcm.size(), frames = size_t(count) * kFrameSamples;
      result.pcm.resize(old_size + 2 * frames);
      auto* samples = result.pcm.data() + old_size;
      std::memcpy(samples, packet.data() + 2, 2 * frames * sizeof(float));
      if (result.first_ms < 0) result.first_ms = Milliseconds(start);
      if (callback && !callback(samples, frames)) result.stopped = true;
    }
  }

  AndroidAudioHint hint_;
  Json manifest_;
  Device device_;
  Object<cl_program> control_;
  Mem prompts_, reference_codes_, waveform_, hidden_, seen_, random_, frame_, rng_, state_, pcm_;
  Mem codes_, packet_;
  std::unique_ptr<ResidentGlobal> global_;
  std::unique_ptr<ResidentCodec> codec_;
  std::unique_ptr<ResidentSampler> sampler_;
  BlockPlans blocks_;
  std::unique_ptr<CommandBuffer> reference_encode_;
  std::vector<float> reference_upload_;
  size_t reference_plan_samples_ = 0;
  std::map<int, std::unique_ptr<CommandBuffer>> text_prefills_;
  int exact_codebooks_, tail_passes_;
  bool hold_tail_;
  bool skip_finished_;
  int max_frames_ = 0, reference_rows_ = 0, plan_window_ = -1;
  int reference_cap_ = kMaxReferenceFrames;
  int generation_chunk_frames_ = kPcmBlock;
  bool ended_ = false;
};

}  // namespace moss::gpu
