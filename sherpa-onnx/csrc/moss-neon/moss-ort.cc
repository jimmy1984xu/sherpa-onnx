#include "moss-ort.h"

#include <dlfcn.h>
#include <stdexcept>
#include <string>
#include <string_view>

namespace sherpa_onnx {

const char* InitializeMossOrt() {
  static const char* version = [] {
    Dl_info caller{};
    if (!dladdr(reinterpret_cast<const void*>(&InitializeMossOrt), &caller) ||
        !caller.dli_fname)
      throw std::runtime_error("Cannot locate the MOSS native runtime");
    const std::string module = caller.dli_fname;
    const auto separator = module.find_last_of('/');
    const std::string peer = separator == std::string::npos
        ? "./libmossort.so" : module.substr(0, separator + 1) + "libmossort.so";
    void* library = dlopen(peer.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!library) throw std::runtime_error(peer + ": " + dlerror());
    const auto get_api = reinterpret_cast<decltype(&OrtGetApiBase)>(
        dlsym(library, "OrtGetApiBase"));
    const auto* base = get_api ? get_api() : nullptr;
    if (!base || std::string_view(base->GetVersionString()) != "1.32.0" ||
        !base->GetApi(ORT_API_VERSION)) {
      dlclose(library);
      throw std::runtime_error("MOSS NEON requires the isolated ORT 1.32.0");
    }
    // The API table and custom-op domain live until process exit.
    MossOrt::InitApi(base->GetApi(ORT_API_VERSION));
    return base->GetVersionString();
  }();
  return version;
}
}
