#include "offline-tts-pocket-neon.h"

#include <array>
#include <cctype>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string_view>
#include <utility>

#include "sherpa-onnx/csrc/resample.h"
#include "sherpa-onnx/csrc/moss-audio.h"
#include "sherpa-onnx/csrc/pocket-tts-aot.h"
#include "sherpa-onnx/csrc/neon-threads.h"
#include "sherpa-onnx/csrc/voice-reference.h"

namespace sherpa_onnx {
namespace {
using namespace moss;
constexpr int kPocketRate = 24000;
constexpr int kLatent = 32;
constexpr int kEmbedding = 1024;
constexpr int kMaxText = 50;
constexpr int kPcmPerFrame = 1920;

Ort::Value View(const Ort::Value& value) {
  switch (value.GetTensorTypeAndShapeInfo().GetElementType()) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: return borrowTensor<bool>(value);
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return borrowTensor<int64_t>(value);
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return borrowTensor<float>(value);
    default: throw std::runtime_error("Unknown Pocket TTS state type");
  }
}

bool StartsWith(std::string_view value, std::string_view prefix) {
  return value.substr(0, prefix.size()) == prefix;
}

bool EndsWith(std::string_view value, std::string_view suffix) {
  return value.size() >= suffix.size() && value.substr(value.size() - suffix.size()) == suffix;
}

void ReplaceAll(std::string& text, const std::string& from, const std::string& to) {
  for (size_t pos = 0; (pos = text.find(from, pos)) != std::string::npos; pos += to.size())
    text.replace(pos, from.size(), to);
}

std::string Normalize(std::string text, const std::string& language) {
  ReplaceAll(text, "’", "'");
  ReplaceAll(text, "‘", "'");
  if (language == "spanish") {
    for (const char* symbol : {"\"", "“", "”", "„", "«", "»", "(", ")", "[", "]", "¡", "¿"})
      ReplaceAll(text, symbol, "");
    ReplaceAll(text, "–", ",");
  }
  std::istringstream words(text);
  std::string clean, word;
  while (words >> word) {
    if (!clean.empty()) clean += ' ';
    clean += word;
  }
  require(!clean.empty(), "Pocket TTS text is empty after normalization");
  if (static_cast<unsigned char>(clean.front()) < 128)
    clean.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(clean.front())));
  for (const auto& [lower, upper] : std::vector<std::pair<std::string, std::string>>{
           {"á", "Á"}, {"é", "É"}, {"í", "Í"}, {"ó", "Ó"}, {"ú", "Ú"}, {"ñ", "Ñ"}, {"ü", "Ü"}}) {
    if (StartsWith(clean, lower)) clean.replace(0, lower.size(), upper);
  }
  while (EndsWith(clean, ",") || EndsWith(clean, ";") || EndsWith(clean, ":") ||
         EndsWith(clean, "-") || EndsWith(clean, "–") || EndsWith(clean, "—")) {
    if (EndsWith(clean, "–") || EndsWith(clean, "—")) clean.resize(clean.size() - 3);
    else clean.pop_back();
  }
  require(!clean.empty(), "Pocket TTS text has no tokens");
  if (!EndsWith(clean, ".") && !EndsWith(clean, "!") && !EndsWith(clean, "?") && !EndsWith(clean, "…"))
    clean += '.';
  return clean;
}

TensorMap Reuse(const TensorMap& source) {
  TensorMap state;
  for (const auto& [name, value] : source) state.emplace(name, View(value));
  return state;
}

void NextState(TensorMap& state, TensorMap& outputs) {
  for (auto& [name, value] : state) value = std::move(outputs.at("out_" + name));
}

template <typename T>
Ort::Value Input(T* data, size_t size, const std::vector<int64_t>& shape) {
  static const auto cpu = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
  return Ort::Value::CreateTensor<T>(cpu, data, size, shape.data(), shape.size());
}

void EndOnPause(std::vector<float>& audio) {
  constexpr size_t frame = kPocketRate / 50;
  const size_t frames = audio.size() / frame;
  if (!frames) return;
  std::vector<double> energy(frames);
  for (size_t i = 0; i < frames; ++i) {
    const auto* first = audio.data() + i * frame;
    energy[i] = std::inner_product(first, first + frame, first, 0.0) / frame;
  }
  const double peak = *std::max_element(energy.begin(), energy.end());
  const double cutoff = peak * std::pow(10.0, -3.5);
  const auto loud = std::find_if(energy.rbegin(), energy.rend(), [cutoff](double x) { return x > cutoff; });
  if (loud == energy.rend()) return;
  audio.resize((loud.base() - energy.begin()) * frame);
  for (size_t i = 0; i < frame; ++i)
    audio[audio.size() - frame + i] *= 1.f - static_cast<float>(i) / (frame - 1);
  audio.resize(audio.size() + kPcmPerFrame, 0.f);
}
}  // namespace

OfflineTtsPocketNeonImpl::OfflineTtsPocketNeonImpl(const std::string& model,
                                                 const std::string& language, int num_threads)
    : bundle_([&] {
        require(language == "en" || language == "es", "Pocket TTS language must be en or es");
        const auto file = transai::aot::File::Open(model);
        require(file->manifest().at("architecture").at("family") == "pocket-tts",
                "Expected a Pocket TTS AOT");
        transai::aot::RequireMappedOrtGraph(*file, InitializeMossOrt());
        return json::parse(file->Text("tts/" + language + "-bundle.json"));
      }()),
      env_(ORT_LOGGING_LEVEL_WARNING, "pocket_tts"),
      encoder_(env_, model + "/tts/" + language + "-mimi_encoder.ort", neon::ResolveNumThreads(num_threads)),
      text_(env_, model + "/tts/" + language + "-text_conditioner.ort", neon::ResolveNumThreads(num_threads)),
      main_(env_, model + "/tts/" + language + "-flow_lm_main.ort", neon::ResolveNumThreads(num_threads)),
      flow_(env_, model + "/tts/" + language + "-flow_lm_flow.ort", neon::ResolveNumThreads(num_threads)),
      decoder_(env_, model + "/tts/" + language + "-mimi_decoder.ort", neon::ResolveNumThreads(num_threads)) {
  require(bundle_.at("language") == (language == "es" ? "spanish" : "english_2026-04") &&
              bundle_.at("sample_rate") == kPocketRate &&
              bundle_.at("insert_bos_before_voice") == true && bundle_.at("encoder_includes_bos") == true,
          "Invalid Pocket TTS language bundle");
  const auto status = tokenizer_.LoadFromSerializedProto(
      transai::aot::File::Open(model)->Text("tts/" + language + "-tokenizer.model"));
  require(status.ok(), status.ToString());
}

OfflineTtsPocketNeonImpl::State OfflineTtsPocketNeonImpl::Initialize(const moss::json& specs) {
  State state;
  for (const auto& spec : specs) {
    const auto shape = spec.at("shape").get<std::vector<int64_t>>();
    const auto dtype = spec.at("dtype").get<std::string>();
    const auto fill = spec.at("fill").get<std::string>();
    require(fill == "empty" || fill == "zeros" || fill == "ones" || fill == "nan", "Unknown state initializer");
    Ort::Value value{nullptr};
    if (dtype == "float32") {
      const float initial = fill == "nan" ? std::numeric_limits<float>::quiet_NaN() : (fill == "ones" ? 1.f : 0.f);
      value = filled<float>(shape, initial);
    } else if (dtype == "int64") {
      value = filled<int64_t>(shape, fill == "ones" ? 1 : 0);
    } else if (dtype == "bool") {
      value = filled<bool>(shape, fill == "ones");
    } else {
      throw std::runtime_error("Unsupported Pocket TTS state dtype " + dtype);
    }
    state.emplace(spec.at("input_name").get<std::string>(), std::move(value));
  }
  return state;
}

OfflineTtsPocketNeonImpl::State OfflineTtsPocketNeonImpl::RunMain(
    Ort::Value sequence, Ort::Value embedding, State& state) const {
  State inputs = Reuse(state);
  inputs.emplace("sequence", std::move(sequence));
  inputs.emplace("text_embeddings", std::move(embedding));
  auto output = main_.run(std::move(inputs));
  NextState(state, output);
  return output;
}

MossOrt::Value OfflineTtsPocketNeonImpl::EncodeReference(const GenerationConfig& config) const {
  require(config.reference_sample_rate > 0 && !config.reference_audio.empty() &&
              config.reference_audio.size() <= 30ULL * config.reference_sample_rate &&
              std::all_of(config.reference_audio.begin(), config.reference_audio.end(),
                          [](float value) { return std::isfinite(value); }),
          "Pocket TTS requires up to 30 seconds of finite mono reference PCM");
  auto audio = config.reference_audio;
  if (config.reference_sample_rate != kPocketRate) {
    const float cutoff = .495f * std::min(config.reference_sample_rate, kPocketRate);
    LinearResample resampler(config.reference_sample_rate, kPocketRate, cutoff, 6);
    resampler.Resample(config.reference_audio.data(), config.reference_audio.size(), true, &audio);
  }
  require(!audio.empty() && audio.size() <= 30 * kPocketRate, "Pocket TTS reference exceeds 30 seconds");
  EndOnPause(audio);
  audio.resize((audio.size() + kPcmPerFrame - 1) / kPcmPerFrame * kPcmPerFrame, 0.f);
  State inputs;
  inputs.emplace("audio", Input(audio.data(), audio.size(), {1, 1, static_cast<int64_t>(audio.size())}));
  return std::move(encoder_.run(std::move(inputs)).at("latents"));
}

void OfflineTtsPocketNeonImpl::SetPrefix(MossOrt::Value encoded) const {
  auto prefix = Initialize(bundle_.at("flow_lm_state_manifest"));
  RunMain(filled<float>({1, 0, kLatent}, 0.f), std::move(encoded), prefix);
  prefix_ = std::move(prefix);
}

void OfflineTtsPocketNeonImpl::PrepareLocked(const GenerationConfig& config) const {
  if (reference_rate_ > 0 && reference_rate_ == config.reference_sample_rate &&
      reference_ == config.reference_audio) return;
  SetPrefix(EncodeReference(config));
  reference_ = config.reference_audio;
  reference_rate_ = config.reference_sample_rate;
}

std::vector<uint8_t> OfflineTtsPocketNeonImpl::PrepareVoiceReference(
    const GenerationConfig& config, bool export_vector) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!export_vector) {
    PrepareLocked(config);
    return {};
  }
  const auto encoded = EncodeReference(config);
  const auto info = encoded.GetTensorTypeAndShapeInfo();
  const auto shape = info.GetShape();
  require(shape.size() == 3 && shape[0] == 1 && shape[2] == kEmbedding &&
          shape[1] > 0 && shape[1] <= 384, "Invalid Pocket reference embedding shape");
  return voice_reference::Pack(encoded.GetTensorData<float>(), info.GetElementCount());
}

void OfflineTtsPocketNeonImpl::LoadVoiceReference(const std::vector<uint8_t>& payload) {
  const auto embedding = voice_reference::Unpack<float>(payload);
  require(embedding.size() % kEmbedding == 0 && embedding.size() <= 384 * kEmbedding &&
          voice_reference::Finite(embedding), "Invalid Pocket reference embedding");
  std::lock_guard<std::mutex> lock(mutex_);
  SetPrefix(tensor(embedding.data(), {1, static_cast<int64_t>(embedding.size() / kEmbedding), kEmbedding}));
  reference_.clear();
  reference_rate_ = 0;
}

double OfflineTtsPocketNeonImpl::PrepareReference(const GenerationConfig& config) const {
  const auto start = Clock::now();
  std::lock_guard<std::mutex> lock(mutex_);
  PrepareLocked(config);
  return seconds(start) * 1000;
}

std::vector<std::vector<int64_t>> TokenizePocketText(
    const sentencepiece::SentencePieceProcessor& tokenizer, const std::string& text,
    const std::string& language) {
  const auto normalized = Normalize(text, language);
  std::vector<int> ids;
  require(tokenizer.Encode(normalized, &ids).ok() && !ids.empty(), "Pocket TTS tokenization failed");
  std::vector<std::vector<int64_t>> chunks;
  for (size_t offset = 0; offset < ids.size();) {
    size_t end = std::min(ids.size(), offset + kMaxText);
    if (end < ids.size()) {
      const size_t floor = offset + kMaxText / 2;
      for (size_t candidate = end; candidate > floor; --candidate) {
        const auto& piece = tokenizer.IdToPiece(ids[candidate - 1]);
        if (EndsWith(piece, ".") || EndsWith(piece, "!") || EndsWith(piece, "?") ||
            EndsWith(piece, ",") || EndsWith(piece, ";") || EndsWith(piece, ":")) {
          end = candidate;
          break;
        }
      }
      while (end > floor && !StartsWith(tokenizer.IdToPiece(ids[end]), "▁") &&
             !EndsWith(tokenizer.IdToPiece(ids[end - 1]), ".")) --end;
    }
    chunks.emplace_back(ids.begin() + offset, ids.begin() + end);
    offset = end;
  }
  return chunks;
}

GeneratedAudio OfflineTtsPocketNeonImpl::Generate(const std::string& text,
                                                 const GenerationConfig& config,
                                                 GeneratedAudioCallback callback) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto chunks = TokenizePocketText(tokenizer_, text, bundle_.at("language"));
  if (!config.use_prepared_reference) PrepareLocked(config);
  require(!prefix_.empty(), "Missing Pocket voice reference");
  const auto seed = moss::Seed(config, 20261126);
  const float temperature = bundle_.at("language") == "spanish" ? .2f : .3f;
  constexpr float eos = -4.f;
  constexpr int batch = 8, tail = 3;

  std::mt19937 random(seed);
  std::normal_distribution<float> normal(0.f, 1.f);
  GeneratedAudio result;
  result.sample_rate = kPocketRate;
  bool running = true;
  for (const auto& tokens : chunks) {
    State state = Reuse(prefix_);
    State input;
    input.emplace("token_ids", tensor(tokens.data(), {1, static_cast<int64_t>(tokens.size())}));
    auto embedding = std::move(text_.run(std::move(input)).at("embeddings"));
    RunMain(filled<float>({1, 0, kLatent}, 0.f), std::move(embedding), state);
    auto decoder_state = Initialize(bundle_.at("mimi_state_manifest"));
    std::array<float, kLatent> current;
    current.fill(std::numeric_limits<float>::quiet_NaN());
    std::vector<float> pending;
    pending.reserve(batch * kLatent);
    int stop = -1;
    bool first = result.samples.empty();
    auto emit = [&] {
      if (pending.empty()) return;
      State call = Reuse(decoder_state);
      call.emplace("latent", Input(pending.data(), pending.size(),
                                   {1, static_cast<int64_t>(pending.size() / kLatent), kLatent}));
      auto output = decoder_.run(std::move(call));
      NextState(decoder_state, output);
      const auto& pcm = output.at("audio_frame");
      const auto count = pcm.GetTensorTypeAndShapeInfo().GetElementCount();
      const float* samples = pcm.GetTensorData<float>();
      require(count == (pending.size() / kLatent) * kPcmPerFrame, "Unexpected decoder sample count");
      if (callback) running = callback(samples, static_cast<int32_t>(count), 0.f);
      result.samples.insert(result.samples.end(), samples, samples + count);
      pending.clear();
      first = false;
    };
    const int limit = std::min(500, static_cast<int>(std::ceil((tokens.size() / 3. + 2) * 12.5)));
    for (int step = 0; running && step < limit; ++step) {
      auto output = RunMain(Input(current.data(), current.size(), {1, 1, kLatent}),
                            filled<float>({1, 0, kEmbedding}, 0.f), state);
      if (stop < 0 && output.at("eos_logit").GetTensorData<float>()[0] > eos) stop = step;
      if (stop >= 0 && step >= stop + tail) break;
      for (auto& value : current) value = normal(random) * std::sqrt(temperature);
      float s = 0.f, t = 1.f;
      State request;
      request.emplace("c", View(output.at("conditioning")));
      request.emplace("s", Input(&s, 1, {1, 1}));
      request.emplace("t", Input(&t, 1, {1, 1}));
      request.emplace("x", Input(current.data(), current.size(), {1, kLatent}));
      const auto flow = flow_.run(std::move(request));
      const auto* direction = flow.at("flow_dir").GetTensorData<float>();
      for (int i = 0; i < kLatent; ++i) current[i] += direction[i];
      pending.insert(pending.end(), current.begin(), current.end());
      if (first || pending.size() == static_cast<size_t>(batch * kLatent)) emit();
    }
    if (running) emit();
    if (!running) break;
  }
  return result;
}

}  // namespace sherpa_onnx
