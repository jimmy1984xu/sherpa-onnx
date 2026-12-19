#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace transai::nemotron {

inline constexpr std::size_t kMaxSamples = 3600 * 16000;

class Runtime {
public:
    Runtime(const std::string& path, int num_threads);
    ~Runtime();
    void ResetContinuity();
    std::string ProcessSegment(const int16_t* pcm, size_t count, int64_t offset_samples);
    std::string Process(const int16_t* pcm, size_t count, const std::string& id) const;

private:
    struct Impl;
    struct Session;
    std::unique_ptr<Impl> impl_;
    std::unique_ptr<Session> session_;
};

}  // namespace transai::nemotron
