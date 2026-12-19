#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace sherpa_onnx::voice_reference {

using Bytes = std::vector<uint8_t>;
inline constexpr size_t kMaxPayload = 4U * 1024 * 1024;
inline constexpr char kMagic[] = "TAIVREF1";

template <typename T>
Bytes Pack(const T* data, size_t count) {
  if (!count || count > kMaxPayload / sizeof(T))
    throw std::invalid_argument("Invalid voice reference size");
  Bytes payload(count * sizeof(T));
  std::memcpy(payload.data(), data, payload.size());
  return payload;
}

template <typename T>
std::vector<T> Unpack(const Bytes& payload) {
  if (payload.empty() || payload.size() > kMaxPayload || payload.size() % sizeof(T))
    throw std::invalid_argument("Invalid voice reference payload size");
  std::vector<T> data(payload.size() / sizeof(T));
  std::memcpy(data.data(), payload.data(), payload.size());
  return data;
}

inline bool Finite(const std::vector<float>& data) {
  return std::all_of(data.begin(), data.end(), [](float v) { return std::isfinite(v); });
}

inline uint64_t PayloadChecksum(const Bytes& payload) {
  uint64_t hash = 14695981039346656037ULL;
  for (uint8_t b : payload) hash = (hash ^ b) * 1099511628211ULL;
  return hash;
}

inline void Save(const char* path, const std::string& identity, const Bytes& payload) {
  if (!path || !*path || identity.empty() || identity.size() > 65536 ||
      payload.empty() || payload.size() > kMaxPayload)
    throw std::invalid_argument("Invalid voice reference output");
  const uint32_t sizes[] = {static_cast<uint32_t>(identity.size()),
                            static_cast<uint32_t>(payload.size())};
  const uint64_t checksum = PayloadChecksum(payload);
  auto* file = std::fopen(path, "wbx");
  if (!file) throw std::runtime_error("Cannot create voice reference file (use a new path)");
  const bool written = std::fwrite(kMagic, 1, 8, file) == 8 &&
      std::fwrite(sizes, sizeof(uint32_t), 2, file) == 2 &&
      std::fwrite(&checksum, sizeof(checksum), 1, file) == 1 &&
      std::fwrite(identity.data(), 1, identity.size(), file) == identity.size() &&
      std::fwrite(payload.data(), 1, payload.size(), file) == payload.size();
  const int closed = std::fclose(file);
  if (!written || closed != 0) {
    std::remove(path);
    throw std::runtime_error("Cannot write voice reference file");
  }
}

inline Bytes Load(const char* path, const std::string& identity) {
  std::ifstream file(path, std::ios::binary);
  char magic[8];
  uint32_t sizes[2];
  uint64_t checksum;
  if (!file.read(magic, sizeof(magic)) || std::memcmp(magic, kMagic, sizeof(magic)) ||
      !file.read(reinterpret_cast<char*>(sizes), sizeof(sizes)) ||
      !file.read(reinterpret_cast<char*>(&checksum), sizeof(checksum)) ||
      !sizes[0] || sizes[0] > 65536 || !sizes[1] || sizes[1] > kMaxPayload)
    throw std::runtime_error("Invalid voice reference header");
  std::string actual(sizes[0], '\0');
  if (!file.read(actual.data(), actual.size()) || actual != identity)
    throw std::runtime_error("Voice reference belongs to a different AOT or language");
  Bytes payload(sizes[1]);
  if (!file.read(reinterpret_cast<char*>(payload.data()), payload.size()) ||
      file.peek() != std::char_traits<char>::eof() || PayloadChecksum(payload) != checksum)
    throw std::runtime_error("Voice reference data is truncated or corrupt");
  return payload;
}

}  // namespace sherpa_onnx::voice_reference
