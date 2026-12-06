#pragma once

#include <memory>
#include <string>

namespace sherpa_onnx {
class OfflineTts;

std::string MossAotProvider(const std::string& model);
std::unique_ptr<OfflineTts> CreateMossAotTts(
    const std::string& model, const std::string& provider, int num_threads);
}
