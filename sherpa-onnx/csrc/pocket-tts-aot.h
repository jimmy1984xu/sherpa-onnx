#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sentencepiece {
class SentencePieceProcessor;
}

namespace sherpa_onnx {
class OfflineTts;
std::string PocketAotProvider(const std::string& model);
std::unique_ptr<OfflineTts> CreatePocketAotTts(
    const std::string& model, const std::string& provider,
    const std::string& language, int num_threads);
std::vector<std::vector<int64_t>> TokenizePocketText(
    const sentencepiece::SentencePieceProcessor& tokenizer, const std::string& text,
    const std::string& language);
}
