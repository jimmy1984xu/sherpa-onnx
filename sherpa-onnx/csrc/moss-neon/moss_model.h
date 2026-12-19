#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "mapped-ort-graph.h"
#include "sherpa-onnx/csrc/neon-threads.h"

namespace sherpa_onnx::moss {

using I32 = int32_t;

constexpr int kRate = 48000;
constexpr int kChannels = 2;

inline I32 intScalar(const Ort::Value& value) {
    return value.GetTensorData<I32>()[0];
}

inline bool continues(const Ort::Value& value) {
    switch (value.GetTensorTypeAndShapeInfo().GetElementType()) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: return value.GetTensorData<bool>()[0];
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return value.GetTensorData<int64_t>()[0] != 0;
        default: return intScalar(value) != 0;
    }
}

inline json readModel(const std::string& root) {
    auto file = transai::aot::File::Open(root);
    transai::aot::RequireMappedOrtGraph(*file, InitializeMossOrt());
    return json::parse(file->Text("tts/moss.json"));
}

struct CodecState {
    enum Kind { Offset, Cache, Position };
    std::string input;
    std::string output;
    std::vector<int64_t> shape;
    Kind kind;

    Ort::Value initial() const {
        if (kind == Cache) return filled<float>(shape, 0.0f);
        return filled<I32>(shape, kind == Position ? -1 : 0);
    }
};

struct DecodeCache {
    DecodeCache(const std::string& name, const Ort::Value& source, int64_t length, int64_t capacity)
        : past("past_" + name.substr(8)), present(name) {
        auto shape = source.GetTensorTypeAndShapeInfo().GetShape();
        require(shape.size() == 4 && shape[0] == 1 && shape[1] == length && shape[2] > 0 && shape[3] > 0,
                "unexpected global prefill cache shape");
        heads = shape[2];
        width = shape[3];
        data.reset(new float[size_t(capacity) * heads * width]);
        std::copy_n(source.GetTensorData<float>(), size_t(length) * heads * width, data.get());
    }

    Ort::Value view(int64_t length) const {
        const std::array<int64_t, 4> shape{1, length, heads, width};
        static const auto cpu = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
        return Ort::Value::CreateTensor<float>(cpu, data.get(), size_t(length) * heads * width,
                                               shape.data(), shape.size());
    }

    std::string past, present;
    int64_t heads, width;
    std::unique_ptr<float[]> data;
};

struct Result {
    double first = -1;
    double total = 0;
    bool stopped = false;
    I32 codecWindow = 0;
    std::vector<float> pcm;
};

struct PreparedReference {
    TensorMap prefix;
    I32 prefixLength = 0;
};

using PcmCallback = std::function<bool(const float*, size_t)>;

class Moss {
public:
    explicit Moss(const std::string& root, int num_threads)
        : threads_(neon::ResolveNumThreads(num_threads)), manifest_(readModel(root)), tts_(manifest_.at("tts")),
          templates_(manifest_.at("templates")), codec_(manifest_.at("codec")),
          nVq_(tts_.at("n_vq")), width_(nVq_ + 1), bins_(tts_.at("audio_codebook_sizes").at(0)),
          frameCap_(manifest_.at("generation").at("max_new_frames")),
          env_(ORT_LOGGING_LEVEL_WARNING, "moss_nano"),
          encoder_(env_, path(root, "encode"), threads_),
          prefill_(std::make_unique<Graph>(env_, path(root, "prefill"), threads_)),
          decode_(env_, path(root, "decode"), threads_),
          sampler_(env_, path(root, "sample"), threads_),
          codecStep_(env_, path(root, "codec"), threads_) {
        require(codec_.at("sample_rate") == kRate && codec_.at("channels") == kChannels
                && codec_.at("num_quantizers") == nVq_, "unexpected codec config");
        for (const auto& spec : codec_.at("transformer_offsets")) {
            states_.push_back({spec.at("input_name"), spec.at("output_name"), spec.at("shape"), CodecState::Offset});
        }
        for (const auto& spec : codec_.at("attention_caches")) {
            states_.push_back({spec.at("offset_input_name"), spec.at("offset_output_name"),
                               spec.at("offset_shape"), CodecState::Offset});
            states_.push_back({spec.at("cached_keys_input_name"), spec.at("cached_keys_output_name"),
                               spec.at("cache_shape"), CodecState::Cache});
            states_.push_back({spec.at("cached_values_input_name"), spec.at("cached_values_output_name"),
                               spec.at("cache_shape"), CodecState::Cache});
            states_.push_back({spec.at("cached_positions_input_name"), spec.at("cached_positions_output_name"),
                               spec.at("positions_shape"), CodecState::Position});
        }
        cachePrefix();
        prefill_ = std::make_unique<Graph>(env_, path(root, "continue_prefill"), threads_);
        for (const auto& spec : states_) initialCodec_.emplace(spec.input, spec.initial());
    }

    I32 codecWindow(const std::string& text) const {
        const I32 cap = manifest_.value("pcm_ascii_window", 0);
        if (cap <= 0 || text.empty()) return 0;
        return std::all_of(text.begin(), text.end(), [](unsigned char c) { return c < 0x80; }) ? cap : 0;
    }

    PreparedReference prepareReference(const float* pcm, I32 samples) {
        return prepareReference(encodeVoice(pcm, samples));
    }

    std::vector<I32> encodeVoice(const float* pcm, I32 samples) {
        require(pcm && samples > 0, "a 48 kHz planar stereo reference is required");
        return encodeReference(pcm, samples);
    }

    PreparedReference prepareReference(const std::vector<I32>& codes) {
        require(!codes.empty() && codes.size() % nVq_ == 0 &&
                std::all_of(codes.begin(), codes.end(), [&](I32 code) { return code >= 0 && code < bins_; }),
                "invalid reference codec frames");
        auto rows = clonePrefixRows(codes);
        PreparedReference reference;
        reference.prefixLength = rows.size() / width_;
        require(reference.prefixLength > prefixLength_, "empty speaker prefix");
        rows.erase(rows.begin(), rows.begin() + prefixLength_ * width_);
        auto outputs = runPrefill(rows, prefixLength_, prefix_);
        for (auto& [name, value] : outputs) {
            if (name.rfind("present_", 0) == 0) reference.prefix.emplace("past_" + name.substr(8), std::move(value));
        }
        require(reference.prefix.size() == prefix_.size(), "speaker cache is incomplete");
        return reference;
    }

    Result synthesizePrepared(const json& request, const PreparedReference& reference) {
        const auto start = Clock::now();
        return synthesizePrepared(reference, request.at("ids"), request.at("pauses"), request.at("seed"), {}, start,
                                  codecWindow(request.value("normalized_text", std::string{})));
    }

    Result synthesizePrepared(const PreparedReference& reference, const std::vector<std::vector<I32>>& chunks,
                              const std::vector<I32>& pauses, uint32_t seed, const PcmCallback& callback = {},
                              Clock::time_point start = Clock::now(), I32 codecWindow = 0) {
        return generatePrepared(reference, chunks, pauses, seed, callback, start, codecWindow);
    }

private:
    Result generatePrepared(const PreparedReference& reference, const std::vector<std::vector<I32>>& chunks,
                            const std::vector<I32>& pauses, uint32_t seed, const PcmCallback& callback,
                            Clock::time_point start, I32 codecWindow) {
        require(!chunks.empty() && pauses.size() >= chunks.size()-1, "empty or invalid text chunks");
        Result result;
        result.codecWindow = codecWindow;
        std::mt19937 rng(seed);
        for (size_t i = 0; i < chunks.size() && !result.stopped; ++i) {
            if (i > 0) {
                require(pauses[i-1] >= 0, "negative pause");
                const size_t pause = size_t(pauses[i-1]) * kChannels;
                const size_t offset = result.pcm.size();
                result.pcm.resize(result.pcm.size() + pause, 0);
                if (pause && callback && !callback(result.pcm.data()+offset, pause/kChannels)) {
                    result.stopped = true;
                    break;
                }
            }
            generate(chunks[i], reference, rng, start, callback, result);
        }
        result.total = seconds(start);
        require(result.first >= 0 && !result.pcm.empty(), "synthesis emitted no audio");
        return result;
    }

    std::string path(const std::string& root, const char* key) const {
        auto name = manifest_.at("graphs").at(key).get<std::string>();
        require(name.size() > 5 && name.compare(name.size() - 5, 5, ".onnx") == 0 &&
                name.find_first_of("/\\") == std::string::npos, "invalid MOSS graph name");
        name.replace(name.size() - 5, 5, ".ort");
        return root + "/tts/" + name;
    }

    void cachePrefix() {
        auto tokens = templates_.at("user_prompt_prefix_token_ids").get<std::vector<I32>>();
        tokens.push_back(tts_.at("audio_start_token_id"));
        prefixLength_ = tokens.size();
        std::vector<I32> rows(prefixLength_*width_, tts_.at("audio_pad_token_id").get<I32>());
        for (size_t i = 0; i < tokens.size(); ++i) rows[i*width_] = tokens[i];
        TensorMap input;
        input.emplace("input_ids", tensor(rows.data(), {1,prefixLength_,width_}));
        input.emplace("attention_mask", filled<I32>({1,prefixLength_},1));
        auto output = prefill_->run(std::move(input));
        for (auto& [name, value] : output) {
            if (name.rfind("present_",0) == 0) {
                prefix_.emplace("past_"+name.substr(8),
                                tensor(value.GetTensorData<float>(), value.GetTensorTypeAndShapeInfo().GetShape()));
            }
        }
        require(prefix_.size() == size_t(2*manifest_.at("global_layers").get<int>()), "incomplete prefix KV");
    }

    std::vector<I32> encodeReference(const float* waveform, I32 sampleCount) {
        TensorMap inputs;
        inputs.emplace("waveform", tensor(waveform, {1, kChannels, sampleCount}));
        inputs.emplace("input_lengths", tensor(&sampleCount, {1}));
        auto output = encoder_.run(std::move(inputs));
        const auto count = intScalar(output.at("audio_code_lengths"));
        const auto& codes = output.at("audio_codes");
        require(count > 0 && size_t(count * nVq_) <= codes.GetTensorTypeAndShapeInfo().GetElementCount(),
                "unexpected reference codec shape");
        const auto* data = codes.GetTensorData<I32>();
        return {data, data + count * nVq_};
    }

    void appendText(std::vector<I32>& rows, I32 token) const {
        rows.push_back(token);
        rows.insert(rows.end(), nVq_, tts_.at("audio_pad_token_id").get<I32>());
    }

    void appendTextIds(std::vector<I32>& rows, const std::vector<I32>& ids) const {
        for (I32 token : ids) appendText(rows, token);
    }

    std::vector<I32> clonePrefixRows(const std::vector<I32>& reference) const {
        std::vector<I32> rows;
        appendTextIds(rows, templates_.at("user_prompt_prefix_token_ids"));
        appendText(rows, tts_.at("audio_start_token_id"));
        for (size_t offset = 0; offset < reference.size(); offset += nVq_) {
            rows.push_back(tts_.at("audio_user_slot_token_id").get<I32>());
            rows.insert(rows.end(), reference.begin() + offset, reference.begin() + offset + nVq_);
        }
        appendText(rows, tts_.at("audio_end_token_id"));
        appendTextIds(rows, templates_.at("user_prompt_after_reference_token_ids"));
        return rows;
    }

    TensorMap runPrefill(const std::vector<I32>& rows, I32 position, const TensorMap& prefix) {
        const I32 length = rows.size() / width_;
        require(length > 0 && position >= 0, "invalid prefill length");
        TensorMap feed;
        feed.emplace("input_ids", tensor(rows.data(), {1, length, width_}));
        feed.emplace("attention_mask", filled<I32>({1, length + position}, 1));
        for (const auto& [name, value] : prefix) {
            feed.emplace(name, borrowTensor<float>(value));
        }
        return prefill_->run(std::move(feed));
    }

    void appendAudio(std::vector<I32>& pending, TensorMap& state, Clock::time_point start,
                     const PcmCallback& callback, Result& result) {
        if (pending.empty()) return;
        I32 count = pending.size() / nVq_;
        state.emplace("audio_codes", tensor(pending.data(), {1, count, nVq_}));
        state.emplace("audio_code_lengths", tensor(&count, {1}));
        if (manifest_.contains("pcm_ascii_window")) {
            state.emplace("codec_window_cap", tensor(&result.codecWindow, {1}));
        }
        auto output = codecStep_.run(std::move(state));
        state.clear();
        for (const auto& spec : states_) state.emplace(spec.input, std::move(output.at(spec.output)));
        pending.clear();
        const auto countSamples = intScalar(output.at("audio_lengths"));
        if (countSamples <= 0) return;
        const auto& audio = output.at("audio");
        const auto shape = audio.GetTensorTypeAndShapeInfo().GetShape();
        require(shape.size() == 3 && shape[0] == 1 && shape[1] == kChannels && shape[2] >= countSamples,
                "unexpected stream PCM shape");
        const auto* pcm = audio.GetTensorData<float>();
        const auto begin = result.pcm.size();
        for (int i = 0; i < countSamples; ++i) {
            for (int channel = 0; channel < kChannels; ++channel) {
                result.pcm.push_back(pcm[shape[2] * channel + i]);
            }
        }
        if (result.first < 0) result.first = seconds(start);
        if (callback && !callback(result.pcm.data()+begin, countSamples)) result.stopped = true;
    }

    void generate(const std::vector<I32>& textIds, const PreparedReference& reference,
                  std::mt19937& rng, Clock::time_point start, const PcmCallback& callback, Result& result) {
        std::vector<I32> rows;
        appendTextIds(rows, textIds);
        appendTextIds(rows, templates_.at("assistant_prompt_prefix_token_ids"));
        appendText(rows, tts_.at("audio_start_token_id"));
        const I32 position = reference.prefixLength;
        I32 pastLength = position + rows.size() / width_;
        std::vector<DecodeCache> decodeCache;
        auto global = runPrefill(rows, position, reference.prefix);
        if (manifest_.value("inplace_global_kv", false)) {
            for (const auto& [name, value] : global) {
                if (name.rfind("present_", 0) == 0) decodeCache.emplace_back(name, value, pastLength, pastLength + frameCap_);
            }
            require(decodeCache.size() == size_t(2 * manifest_.at("global_layers").get<int>()), "incomplete global decode cache");
        }
        TensorMap state;
        for (const auto& spec : states_) {
            const auto& initial = initialCodec_.at(spec.input);
            state.emplace(spec.input, spec.kind == CodecState::Cache
                ? borrowTensor<float>(initial) : borrowTensor<I32>(initial));
        }
        std::vector<I32> seen(nVq_ * bins_, 0);
        std::vector<float> audioRandom(nVq_);
        std::vector<I32> pending;
        std::vector<I32> nextRow(width_);
        nextRow[0] = tts_.at("audio_assistant_slot_token_id").get<I32>();
        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        int step = 0;
        for (; step < frameCap_; ++step) {
            const auto& hidden = global.at("global_hidden");
            const auto shape = hidden.GetTensorTypeAndShapeInfo().GetShape();
            const int64_t hiddenSize = shape.back();
            const auto totalElements = hidden.GetTensorTypeAndShapeInfo().GetElementCount();
            float textRandom = std::min(0.99999994f, uniform(rng));
            for (auto& value : audioRandom) value = std::min(0.99999994f, uniform(rng));
            TensorMap local;
            local.emplace("global_hidden", tensor(hidden.GetTensorData<float>() + totalElements - hiddenSize,
                                                 {1, hiddenSize}));
            local.emplace("repetition_seen_mask", tensor(seen.data(), {1, nVq_, bins_}));
            local.emplace("assistant_random_u", tensor(&textRandom, {1}));
            local.emplace("audio_random_u", tensor(audioRandom.data(), {1, nVq_}));
            auto sampled = sampler_.run(std::move(local));
            if (!continues(sampled.at("should_continue"))) break;
            const auto& sampleIds = sampled.at("frame_token_ids");
            require(sampleIds.GetTensorTypeAndShapeInfo().GetElementCount() == size_t(nVq_),
                    "unexpected sampler width");
            const auto* frame = sampleIds.GetTensorData<I32>();
            for (int i = 0; i < nVq_; ++i) {
                require(frame[i] >= 0 && frame[i] < bins_, "invalid sampled code");
                seen[i * bins_ + frame[i]] = 1;
                nextRow[i+1] = frame[i];
            }
            pending.insert(pending.end(), frame, frame + nVq_);
            const int budget = result.first < 0 ? 1 : 8;
            if (pending.size() >= size_t(budget * nVq_))
                appendAudio(pending, state, start, callback, result);
            if (result.stopped) return;
            TensorMap next;
            next.emplace("input_ids", tensor(nextRow.data(), {1, 1, width_}));
            next.emplace("past_valid_lengths", tensor(&pastLength, {1}));
            TensorMap bindings;
            if (decodeCache.empty()) {
                for (auto& [name, value] : global) {
                    if (name.rfind("present_", 0) == 0) next.emplace("past_" + name.substr(8), std::move(value));
                }
            } else {
                for (const auto& cache : decodeCache) {
                    next.emplace(cache.past, cache.view(pastLength));
                    bindings.emplace(cache.present, cache.view(pastLength + 1));
                }
            }
            global = decode_.run(std::move(next), std::move(bindings));
            ++pastLength;
        }
        appendAudio(pending, state, start, callback, result);
    }

    int threads_;
    json manifest_;
    json tts_;
    json templates_;
    json codec_;
    int nVq_, width_, bins_, frameCap_;
    Ort::Env env_;
    Graph encoder_;
    std::unique_ptr<Graph> prefill_;
    Graph decode_, sampler_, codecStep_;
    I32 prefixLength_ = 0;
    TensorMap prefix_;
    TensorMap initialCodec_;
    std::vector<CodecState> states_;
};

}  // namespace sherpa_onnx::moss
