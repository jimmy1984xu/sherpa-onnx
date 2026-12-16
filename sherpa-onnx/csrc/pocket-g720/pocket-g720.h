#pragma once

#include <memory>
#include <string>

#include "nlohmann/json.hpp"
#include "sherpa-onnx/csrc/offline-tts-impl.h"

namespace sherpa_onnx {

class PocketG720Resident : public OfflineTtsImpl {
 public:
  virtual double PrepareReference(const GenerationConfig& config) const = 0;
  virtual nlohmann::json Profile() const = 0;
};

std::unique_ptr<PocketG720Resident> CreatePocketG720Resident(const std::string& model,
                                                         const std::string& language);

}  // namespace sherpa_onnx
