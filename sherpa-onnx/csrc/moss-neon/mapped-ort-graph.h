#pragma once

#include <algorithm>
#include <chrono>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "moss-ort.h"
#include "nlohmann/json.hpp"
#include "sherpa-onnx/csrc/neon-ort-session.h"

namespace sherpa_onnx::moss {

namespace Ort = MossOrt;
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using TensorMap = std::map<std::string, Ort::Value>;

inline double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

inline void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

template<typename T>
Ort::Value tensor(const T* data, const std::vector<int64_t>& shape) {
    Ort::AllocatorWithDefaultOptions allocator;
    auto value = Ort::Value::CreateTensor<T>(allocator, shape.data(), shape.size());
    const auto count = value.GetTensorTypeAndShapeInfo().GetElementCount();
    std::copy_n(data, count, value.template GetTensorMutableData<T>());
    return value;
}

template<typename T>
Ort::Value filled(const std::vector<int64_t>& shape, T fill) {
    Ort::AllocatorWithDefaultOptions allocator;
    auto value = Ort::Value::CreateTensor<T>(allocator, shape.data(), shape.size());
    std::fill_n(value.template GetTensorMutableData<T>(), value.GetTensorTypeAndShapeInfo().GetElementCount(), fill);
    return value;
}

template<typename T>
Ort::Value borrowTensor(const Ort::Value& value) {
    // ORT session inputs are read-only during Run. The engine retains the backing
    // allocation until all requests are finished.
    const auto info = value.GetTensorTypeAndShapeInfo();
    const auto shape = info.GetShape();
    static const auto cpu = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    return Ort::Value::CreateTensor<T>(cpu, const_cast<T*>(value.GetTensorData<T>()),
                                       info.GetElementCount(), shape.data(), shape.size());
}

inline Ort::SessionOptions options(int threads) {
    Ort::SessionOptions result;
    result.SetIntraOpNumThreads(threads)
        .SetInterOpNumThreads(1)
        .AddConfigEntry("session.intra_op.allow_spinning", "1")
        .AddConfigEntry("session.intra_op.spin_duration_us", "500")
        .AddConfigEntry("session.intra_op.spin_backoff_max", "8")
        .AddConfigEntry("session.force_spinning_stop", "1");
    result.SetExecutionMode(ORT_SEQUENTIAL);
    RegisterMossNeonOps(result);
    transai::aot::SetMappedOrtGraphOptions(result);
    return result;
}

class Graph {
public:
    Graph(Ort::Env& env, const std::string& path, int threads)
        : mapping_(path),
          session_(env, mapping_.data(), mapping_.size(), options(threads)) {
        for (const std::string& name : session_.GetOutputNames()) outputNames_.push_back(name);
        for (const auto& name : outputNames_) outputPointers_.push_back(name.c_str());
    }

    TensorMap run(TensorMap inputs, TensorMap bindings = {}) {
        std::vector<const char*> inputNames;
        std::vector<Ort::Value> values;
        inputNames.reserve(inputs.size());
        values.reserve(inputs.size());
        for (auto& [name, value] : inputs) {
            inputNames.push_back(name.c_str());
            values.push_back(std::move(value));
        }
        std::vector<Ort::Value> result;
        if (!bindings.empty()) {
            result.reserve(outputNames_.size());
            for (const auto& name : outputNames_) {
                auto found = bindings.find(name);
                if (found == bindings.end()) result.emplace_back(nullptr);
                else result.push_back(std::move(found->second));
            }
        }
        if (result.empty()) {
            result = session_.Run(Ort::RunOptions{nullptr}, inputNames.data(), values.data(), values.size(),
                                  outputPointers_.data(), outputPointers_.size());
        } else {
            session_.Run(Ort::RunOptions{nullptr}, inputNames.data(), values.data(), values.size(),
                         outputPointers_.data(), result.data(), result.size());
        }
        TensorMap mapped;
        for (size_t i = 0; i < result.size(); ++i) mapped.emplace(outputNames_[i], std::move(result[i]));
        return mapped;
    }

private:
    transai::aot::Mapping mapping_;
    Ort::Session session_;
    std::vector<std::string> outputNames_;
    std::vector<const char*> outputPointers_;
};

}  // namespace sherpa_onnx::moss
