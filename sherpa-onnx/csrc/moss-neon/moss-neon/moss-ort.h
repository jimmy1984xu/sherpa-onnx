#pragma once

// Every MOSS translation unit uses its own C++ wrapper and API table.
#define ORT_API_MANUAL_INIT
#define Ort MossOrt
#include "onnxruntime_cxx_api.h"
#undef Ort
#undef ORT_API_MANUAL_INIT

namespace sherpa_onnx {
const char* InitializeMossOrt();
void RegisterMossNeonOps(MossOrt::SessionOptions&);
}
