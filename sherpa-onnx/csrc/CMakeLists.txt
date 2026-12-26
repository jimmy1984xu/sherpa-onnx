include_directories(${PROJECT_SOURCE_DIR})

if(SHERPA_ONNX_ENABLE_PYTHON)
  message(STATUS "PYTHON_EXECUTABLE: ${PYTHON_EXECUTABLE}")
  execute_process(
    COMMAND "${PYTHON_EXECUTABLE}" -c "import sys; print('.'.join(sys.version.split('.')[:2]))"
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE PYTHON_VERSION
  )
  message(STATUS "PYTHON_VERSION: ${PYTHON_VERSION}")
endif()

set(sources
  base64-decode.cc
  bbpe.cc
  cat.cc
  circular-buffer.cc
  context-graph.cc
  endpoint.cc
  features.cc
  file-utils.cc
  fst-utils.cc
  homophone-replacer.cc
  hypothesis.cc
  keyword-spotter-impl.cc
  keyword-spotter.cc
  lodr-fst.cc
  math.cc
  normal-data-generator.cc
  offline-canary-model-config.cc
  offline-canary-model.cc
  offline-cohere-transcribe-greedy-search-decoder.cc
  offline-cohere-transcribe-model-config.cc
  offline-cohere-transcribe-model.cc
  offline-ctc-fst-decoder-config.cc
  offline-ctc-fst-decoder.cc
  offline-ctc-greedy-search-decoder.cc
  offline-ctc-model.cc
  offline-dolphin-model-config.cc
  offline-dolphin-model.cc
  offline-fire-red-asr-ctc-model-config.cc
  offline-fire-red-asr-ctc-model.cc
  offline-fire-red-asr-greedy-search-decoder.cc
  offline-fire-red-asr-model-config.cc
  offline-fire-red-asr-model.cc
  offline-lm-config.cc
  offline-lm.cc
  offline-medasr-ctc-model-config.cc
  offline-medasr-ctc-model.cc
  offline-model-config.cc
  offline-moonshine-greedy-search-decoder.cc
  offline-moonshine-model-config.cc
  offline-moonshine-model-v2.cc
  offline-moonshine-model.cc
  offline-moonshine-v2-greedy-search-decoder.cc
  offline-nemo-enc-dec-ctc-model-config.cc
  offline-nemo-enc-dec-ctc-model.cc
  offline-omnilingual-asr-ctc-model-config.cc
  offline-omnilingual-asr-ctc-model.cc
  offline-paraformer-greedy-search-decoder.cc
  offline-paraformer-beam-search-decoder.cc
  offline-paraformer-model-config.cc
  offline-paraformer-model.cc
  offline-recognizer-impl.cc
  offline-recognizer.cc
  offline-rnn-lm.cc
  offline-sense-voice-model-config.cc
  offline-sense-voice-model.cc
  offline-source-separation-impl.cc
  offline-source-separation-model-config.cc
  offline-source-separation-spleeter-model-config.cc
  offline-source-separation-spleeter-model.cc
  offline-source-separation-uvr-model-config.cc
  offline-source-separation-uvr-model.cc
  offline-source-separation.cc
  offline-stream.cc
  offline-tdnn-ctc-model.cc
  offline-tdnn-model-config.cc
  offline-telespeech-ctc-model.cc
  offline-transducer-greedy-search-decoder.cc
  offline-transducer-greedy-search-nemo-decoder.cc
  offline-transducer-model-config.cc
  offline-transducer-model.cc
  offline-transducer-modified-beam-search-decoder.cc
  offline-transducer-modified-beam-search-nemo-decoder.cc
  offline-transducer-nemo-model.cc
  offline-wenet-ctc-model-config.cc
  offline-wenet-ctc-model.cc
  offline-whisper-dtw.cc
  offline-whisper-greedy-search-decoder.cc
  offline-whisper-model-config.cc
  offline-whisper-model.cc
  offline-whisper-timestamp-rules.cc
  offline-zipformer-ctc-model-config.cc
  offline-zipformer-ctc-model.cc
  online-conformer-transducer-model.cc
  online-ctc-fst-decoder-config.cc
  online-ctc-fst-decoder.cc
  online-ctc-greedy-search-decoder.cc
  online-ctc-model.cc
  online-ebranchformer-transducer-model.cc
  online-lm-config.cc
  online-lm.cc
  online-lstm-transducer-model.cc
  online-model-config.cc
  online-nemo-ctc-model-config.cc
  online-nemo-ctc-model.cc
  online-paraformer-model-config.cc
  online-paraformer-model.cc
  online-recognizer-impl.cc
  online-recognizer.cc
  online-rnn-lm.cc
  online-stream.cc
  online-t-one-ctc-model-config.cc
  online-t-one-ctc-model.cc
  online-transducer-decoder.cc
  online-transducer-greedy-search-decoder.cc
  online-transducer-greedy-search-nemo-parakeet-unified-decoder.cc
  online-transducer-greedy-search-nemo-decoder.cc
  online-transducer-model-config.cc
  online-transducer-model.cc
  online-transducer-modified-beam-search-decoder.cc
  online-transducer-nemo-parakeet-unified-model.cc
  online-transducer-nemo-model.cc
  online-wenet-ctc-model-config.cc
  online-wenet-ctc-model.cc
  online-zipformer-transducer-model.cc
  online-zipformer2-ctc-model-config.cc
  online-zipformer2-ctc-model.cc
  online-zipformer2-transducer-model.cc
  onnx-utils.cc
  packed-sequence.cc
  pad-sequence.cc
  parse-options.cc
  phrase-matcher.cc
  provider-config.cc
  provider.cc
  resample.cc
  session.cc
  silero-vad-model-config.cc
  silero-vad-model.cc
  slice.cc
  spoken-language-identification-impl.cc
  spoken-language-identification.cc
  stack.cc
  symbol-table.cc
  ten-vad-model-config.cc
  ten-vad-model.cc
  text-utils.cc
  timer.cc
  transducer-keyword-decoder.cc
  transpose.cc
  unbind.cc
  utils.cc
  vad-model-config.cc
  vad-model.cc
  version.cc
  voice-activity-detector.cc
  wave-reader.cc
  wave-writer.cc
)

# speaker embedding extractor
list(APPEND sources
  speaker-embedding-extractor-impl.cc
  speaker-embedding-extractor-model.cc
  speaker-embedding-extractor-nemo-model.cc
  speaker-embedding-extractor.cc
  speaker-embedding-manager.cc
)

# audio tagging
list(APPEND sources
  audio-tagging-impl.cc
  audio-tagging-label-file.cc
  audio-tagging-model-config.cc
  audio-tagging.cc
  offline-ced-model.cc
  offline-zipformer-audio-tagging-model-config.cc
  offline-zipformer-audio-tagging-model.cc
)

list(APPEND sources
  qnn-config.cc
)

# punctuation
list(APPEND sources
  offline-ct-transformer-model.cc
  offline-punctuation-impl.cc
  offline-punctuation-model-config.cc
  offline-punctuation.cc
  online-cnn-bilstm-model.cc
  online-punctuation-impl.cc
  online-punctuation-model-config.cc
  online-punctuation.cc
)
if(SHERPA_ONNX_ENABLE_RKNN)
  list(APPEND sources
    ./rknn/context-blocking-queue-rknn.cc
    ./rknn/offline-sense-voice-model-rknn.cc
    ./rknn/offline-paraformer-model-rknn.cc
    ./rknn/online-stream-rknn.cc
    ./rknn/online-transducer-greedy-search-decoder-rknn.cc
    ./rknn/online-transducer-modified-beam-search-decoder-rknn.cc
    ./rknn/online-zipformer-ctc-model-rknn.cc
    ./rknn/online-zipformer-transducer-model-rknn.cc
    ./rknn/silero-vad-model-rknn.cc
    ./rknn/transducer-keyword-decoder-rknn.cc
    ./rknn/utils.cc
  )
endif()

if(SHERPA_ONNX_ENABLE_AXERA)
  list(APPEND sources
    ./axera/ax-engine-guard.cc
    ./axera/offline-sense-voice-model-axera.cc
    ./axera/utils.cc
  )
endif()

if(SHERPA_ONNX_ENABLE_AXCL)
  list(APPEND sources
    ./axcl/axcl-engine-guard.cc
    ./axcl/axcl-engine-io-guard.cc
    ./axcl/axcl-engine-io-info-guard.cc
    ./axcl/axcl-manager.cc
    ./axcl/axcl-model.cc
    ./axcl/offline-sense-voice-model-axcl.cc
    ./axcl/utils.cc
  )
endif()

if(SHERPA_ONNX_ENABLE_RKNN OR SHERPA_ONNX_ENABLE_ASCEND_NPU OR SHERPA_ONNX_ENABLE_QNN OR SHERPA_ONNX_ENABLE_AXERA OR SHERPA_ONNX_ENABLE_AXCL)
  list(APPEND sources
    ./rknn/offline-ctc-greedy-search-decoder-rknn.cc
  )
endif()

if(SHERPA_ONNX_ENABLE_ASCEND_NPU)
  list(APPEND sources
    ./ascend/offline-paraformer-model-ascend.cc
    ./ascend/offline-sense-voice-model-ascend.cc
    ./ascend/offline-whisper-model-ascend.cc
    ./ascend/offline-zipformer-ctc-model-ascend.cc
    ./ascend/utils.cc
  )
endif()

if(SHERPA_ONNX_ENABLE_QNN)
  list(APPEND sources
    ./qnn/offline-sense-voice-model-qnn.cc
    ./qnn/offline-paraformer-model-qnn.cc
    ./qnn/offline-zipformer-transducer-model-qnn.cc
    ./qnn/offline-zipformer-ctc-model-qnn.cc
    ./qnn/online-zipformer-transducer-model-qnn.cc
    ./qnn/qnn-backend.cc
    ./qnn/qnn-model.cc
    ./qnn/utils.cc
  )
endif()

list(APPEND sources
  offline-funasr-nano-model-config.cc
  offline-funasr-nano-model.cc
  offline-recognizer-funasr-nano-impl.cc
  funasr-nano-tokenizer.cc
  offline-qwen3-asr-model-config.cc
  offline-qwen3-asr-model.cc
  offline-recognizer-qwen3-asr-impl.cc
  qwen-asr-tokenizer.cc
)

if(SHERPA_ONNX_ENABLE_TTS)
  list(APPEND sources
    character-lexicon.cc
    hifigan-vocoder.cc
    kokoro-multi-lang-lexicon.cc
    lexicon.cc
    matcha-tts-lexicon.cc
    melo-tts-lexicon.cc
    offline-tts-character-frontend.cc
    offline-tts-frontend.cc
    offline-tts-impl.cc
    offline-tts-kitten-model-config.cc
    offline-tts-kitten-model.cc
    offline-tts-kokoro-model-config.cc
    offline-tts-kokoro-model.cc
    offline-tts-matcha-model-config.cc
    offline-tts-matcha-model.cc
    offline-tts-model-config.cc
    offline-tts-pocket-model-config.cc
    offline-tts-pocket-model.cc
    offline-tts-supertonic-impl.cc
    offline-tts-supertonic-model-config.cc
    offline-tts-supertonic-model.cc
    offline-tts-supertonic-unicode-processor.cc
    offline-tts-vits-model-config.cc
    offline-tts-vits-model.cc
    offline-tts-zipvoice-model-config.cc
    offline-tts-zipvoice-model.cc
    offline-tts.cc
    piper-phonemize-lexicon.cc
    sentence-piece-tokenizer.cc
    vocoder.cc
    vocos-vocoder.cc
  )
endif()

list(APPEND sources
  offline-speech-denoiser-dpdfnet-model-config.cc
  offline-speech-denoiser-dpdfnet-model.cc
  offline-speech-denoiser-gtcrn-model-config.cc
  offline-speech-denoiser-gtcrn-model.cc
  offline-speech-denoiser-impl.cc
  offline-speech-denoiser-model-config.cc
  offline-speech-denoiser.cc
  online-speech-denoiser-impl.cc
  online-speech-denoiser.cc
)

if(SHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION)
  list(APPEND sources
    fast-clustering-config.cc
    fast-clustering.cc
    speaker-segmentation-fusion.cc
    speaker-segmentation.cc
    offline-speaker-diarization-impl.cc
    offline-speaker-diarization-result.cc
    offline-speaker-diarization.cc
    offline-speaker-segmentation-model-config.cc
    offline-speaker-segmentation-pyannote-model-config.cc
    offline-speaker-segmentation-pyannote-model.cc
  )
endif()

if(APPLE)
  set_source_files_properties(
    fast-clustering.cc
    PROPERTIES
      COMPILE_OPTIONS "-Wno-unknown-pragmas"
  )
endif()

if(SHERPA_ONNX_ENABLE_CHECK)
  list(APPEND sources log.cc)
endif()

# Always static build
add_library(sherpa-onnx-core STATIC ${sources})
if(ANDROID AND ANDROID_ABI STREQUAL "arm64-v8a")
  # Build the frozen VAD FFT without the ASR KissFFT target's fast-math flags.
  # Prefix its symbols so both implementations can coexist in the C API library.
  get_target_property(silero_fft_dir kissfft SOURCE_DIR)
  set(silero_fft "${silero_fft_dir}/kiss_fft.c" "${silero_fft_dir}/kiss_fftr.c")
  foreach(source IN LISTS silero_fft)
    if(NOT EXISTS "${source}")
      message(FATAL_ERROR "Missing Silero KissFFT source: ${source}")
    endif()
  endforeach()
  set(silero_fft_symbols kiss_fft_alloc kiss_fft kiss_fft_stride kiss_fft_cleanup
    kiss_fft_next_fast_size kiss_fftr_alloc kiss_fftr kiss_fftri)
  foreach(symbol IN LISTS silero_fft_symbols)
    set_property(SOURCE silero-vad-neon-ops.cc ${silero_fft} APPEND
      PROPERTY COMPILE_DEFINITIONS "${symbol}=silero_${symbol}")
  endforeach()
  target_sources(sherpa-onnx-core PRIVATE silero-vad-neon-ops.cc ${silero_fft})
  target_compile_definitions(sherpa-onnx-core PRIVATE SHERPA_ONNX_ENABLE_SILERO_NEON=1)
  set_source_files_properties(silero-vad-neon-ops.cc PROPERTIES COMPILE_OPTIONS
    "-march=armv8.6-a+fp16fml+dotprod;-mtune=cortex-a720;-fno-lto")
  set_source_files_properties(${silero_fft} PROPERTIES COMPILE_OPTIONS
    "-fno-fast-math;-fno-lto")
  target_link_libraries(sherpa-onnx-core kissfft)

  enable_language(ASM)
  set(titanet_kai "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/titanet-kleidiai")
  set(titanet_matmul "${titanet_kai}/kai/ukernels/matmul")
  set(titanet_i8mm "${titanet_matmul}/matmul_clamp_f32_qai8dxp_qsi8cxp/kai_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm")
  set(titanet_kernels titanet-neon-ops.cc
    "${titanet_matmul}/pack/kai_lhs_quant_pack_qai8dxp_f32.c"
    "${titanet_matmul}/pack/kai_rhs_pack_nxk_qsi8cxp_qsi8cx_neon.c"
    "${titanet_i8mm}.c" "${titanet_i8mm}_asm.S")
  foreach(source IN LISTS titanet_kernels)
    if(NOT EXISTS "${source}" AND NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${source}")
      message(FATAL_ERROR "Missing TitaNet KleidiAI source: ${source}")
    endif()
  endforeach()
  install(FILES "${titanet_kai}/LICENSE" DESTINATION lib/licenses/titanet-kleidiai)
  target_sources(sherpa-onnx-core PRIVATE ${titanet_kernels})
  set_source_files_properties(${titanet_kernels} PROPERTIES
    COMPILE_OPTIONS "-O3;-march=armv8.6-a+i8mm;-fno-lto"
    INCLUDE_DIRECTORIES "${titanet_kai};${titanet_matmul}")
  # Nemotron and TTS share the BF16 KleidiAI implementation.
  set(neon_bf16_kernels
    "${titanet_matmul}/pack/kai_lhs_pack_bf16p8x4_f16_neon.c"
    "${titanet_matmul}/pack/kai_rhs_pack_kxn_bf16p12x4biasf32_f16_neon.c"
    "${titanet_matmul}/matmul_clamp_f32_bf16p_bf16p/kai_matmul_clamp_f32_bf16p8x4_bf16p12x4b_8x12_neon_mmla.c")
  set(neon_bf16_sources nemotron-neon/ops.cc)
  if(SHERPA_ONNX_ENABLE_TTS)
    list(APPEND neon_bf16_sources
      matcha-neon/neon_ops.cc piper-neon/neon_ops.cc piper-neon/model.cc)
    target_compile_definitions(sherpa-onnx-core PUBLIC SHERPA_ONNX_ENABLE_MATCHA_NEON=1)
    set(moss_spm "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/sentencepiece-moss")
    set(SPM_ENABLE_SHARED OFF CACHE BOOL "" FORCE)
    set(SPM_ENABLE_TCMALLOC OFF CACHE BOOL "" FORCE)
    set(SPM_DISABLE_EMBEDDED_DATA ON CACHE BOOL "" FORCE)
    set(SPM_ABSL_PROVIDER "provided" CACHE STRING "" FORCE)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    set(moss_saved_shared_libs "${BUILD_SHARED_LIBS}")
    set(BUILD_SHARED_LIBS OFF)
    add_subdirectory("${moss_spm}/third_party/abseil-cpp" moss-abseil EXCLUDE_FROM_ALL)
    add_subdirectory("${moss_spm}" moss-sentencepiece EXCLUDE_FROM_ALL)
    set(BUILD_SHARED_LIBS "${moss_saved_shared_libs}")
    target_link_libraries(sherpa-onnx-core sentencepiece-static)
    target_include_directories(sherpa-onnx-core PRIVATE "${moss_spm}" "${moss_spm}/src")
    target_compile_definitions(sherpa-onnx-core PUBLIC SHERPA_ONNX_ENABLE_MOSS_NEON=1)
    target_sources(sherpa-onnx-core PRIVATE
      moss-neon/moss-ort.cc moss-neon/neon_ops.cc moss-neon/offline-tts-moss-impl.cc moss-tts-aot.cc
      pocket-tts-aot.cc pocket-neon/offline-tts-pocket-neon.cc)
    set_source_files_properties(moss-neon/neon_ops.cc PROPERTIES
      COMPILE_OPTIONS "-O3;-march=armv8.6-a+fp16fml+dotprod+i8mm;-fno-lto"
      INCLUDE_DIRECTORIES "${titanet_kai};${titanet_matmul}")
    set_source_files_properties(moss-neon/offline-tts-moss-impl.cc
      pocket-neon/offline-tts-pocket-neon.cc PROPERTIES COMPILE_OPTIONS "-O3")
    if(SHERPA_ONNX_ENABLE_MALI_G720)
      set(moss_gpu "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/transai-mali-g720")
      set(moss_vendor "${moss_gpu}/core/vendor")
      set(moss_gpu_sources moss-g720/offline-tts-moss-g720-impl.cc pocket-g720/pocket-g720.cc
        "${moss_gpu}/core/generated/command_buffer.cc")
      target_sources(sherpa-onnx-core PRIVATE ${moss_gpu_sources})
      target_compile_definitions(sherpa-onnx-core PRIVATE SHERPA_ONNX_ENABLE_MOSS_G720=1)
      set_source_files_properties(${moss_gpu_sources} PROPERTIES
        COMPILE_OPTIONS "-O3"
        COMPILE_DEFINITIONS CL_ENABLE_BETA_EXTENSIONS
        INCLUDE_DIRECTORIES "${moss_gpu};${moss_vendor};${moss_vendor}/third_party/OpenCL-Headers")
    endif()
  endif()
  target_sources(sherpa-onnx-core PRIVATE ${neon_bf16_kernels} ${neon_bf16_sources}
    nemotron-neon/runtime.cc voxlingua107-neon/runtime.cc voxlingua107-neon/neon-ops.cc)
  set_source_files_properties(${neon_bf16_kernels} ${neon_bf16_sources} PROPERTIES
    COMPILE_OPTIONS "-O3;-march=armv8.6-a+dotprod+i8mm+fp16+bf16;-mtune=cortex-a720;-fno-lto"
    INCLUDE_DIRECTORIES "${titanet_kai};${titanet_matmul}")
  set_source_files_properties(nemotron-neon/runtime.cc PROPERTIES
    COMPILE_OPTIONS "-O3;-ffp-contract=off")
  set_source_files_properties(voxlingua107-neon/runtime.cc PROPERTIES
    COMPILE_OPTIONS "-O3")
  set_source_files_properties(voxlingua107-neon/neon-ops.cc PROPERTIES
    COMPILE_OPTIONS "-O3;-march=armv8.6-a+dotprod+i8mm;-mtune=cortex-a520"
    INCLUDE_DIRECTORIES "${titanet_kai};${titanet_matmul}")
  target_sources(sherpa-onnx-core PRIVATE ct-transformer-neon-ops.cc)
  set_source_files_properties(ct-transformer-neon-ops.cc PROPERTIES
    COMPILE_OPTIONS "-march=armv8.6-a+dotprod+i8mm+fp16;-mtune=cortex-a720;-fno-lto"
    INCLUDE_DIRECTORIES "${titanet_kai};${titanet_matmul}")
  set_property(SOURCE offline-ct-transformer-model.cc APPEND
    PROPERTY COMPILE_DEFINITIONS SHERPA_ONNX_ENABLE_CT_TRANSFORMER_NEON=1)
  set_property(SOURCE speaker-embedding-extractor-nemo-model.cc APPEND
    PROPERTY COMPILE_DEFINITIONS SHERPA_ONNX_ENABLE_TITANET_NEON=1)
endif()
target_sources(sherpa-onnx-core PRIVATE nemotron-cpu/session.cc voxlingua107-cpu/runtime.cc)
if(SHERPA_ONNX_ENABLE_MALI_G720)
  target_sources(sherpa-onnx-core PRIVATE mali-g720/offline-recognizer.cc mali-g720/seaco-recognizer.cc)
  target_compile_definitions(sherpa-onnx-core PUBLIC SHERPA_ONNX_ENABLE_MALI_G720=1)
  target_link_libraries(sherpa-onnx-core ${CMAKE_DL_LIBS})
endif()


if(WIN32 AND SHERPA_ONNX_LINK_D3D)
    target_link_libraries(sherpa-onnx-core dxguid.lib d3d12.lib dxgi.lib dxcore.lib)
endif()


if(TARGET directml)
    target_link_libraries(sherpa-onnx-core directml)
endif()

set_target_properties(
    sherpa-onnx-core
  PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
)

if(APPLE)
  target_compile_options(sherpa-onnx-core PRIVATE
    -Wno-deprecated-declarations
  )
endif()

if(ANDROID_NDK)
  target_link_libraries(sherpa-onnx-core android log)
endif()

target_link_libraries(sherpa-onnx-core
  kaldi-native-fbank-core
  kaldi-decoder-core
  ssentencepiece_core
)
if(DEFINED OHOS AND x${OHOS} STREQUAL xOHOS)
  target_link_libraries(sherpa-onnx-core
    hilog_ndk.z
    rawfile.z
  )
endif()

if(SHERPA_ONNX_ENABLE_RKNN)
  if(DEFINED ENV{SHERPA_ONNX_RKNN_TOOLKIT2_LIB_DIR})
    target_link_libraries(sherpa-onnx-core -L$ENV{SHERPA_ONNX_RKNN_TOOLKIT2_LIB_DIR} -lrknnrt)
  else()
    target_link_libraries(sherpa-onnx-core rknnrt)
  endif()
endif()

if(SHERPA_ONNX_ENABLE_AXERA)
  if(DEFINED ENV{SHERPA_ONNX_AXERA_LIB_DIR})
    target_link_libraries(sherpa-onnx-core
      -L$ENV{SHERPA_ONNX_AXERA_LIB_DIR}
      -lax_engine
      -lax_interpreter
      -lax_sys
      -lpthread
    )
  else()
    target_link_libraries(sherpa-onnx-core
      ax_engine
      ax_interpreter
      ax_sys
      pthread
    )
  endif()
endif()

if(SHERPA_ONNX_ENABLE_AXCL)
  if(DEFINED ENV{SHERPA_ONNX_AXCL_LIB_DIR})
    target_link_libraries(sherpa-onnx-core
      -L$ENV{SHERPA_ONNX_AXCL_LIB_DIR}
      -laxcl_rt
      )
  else()
    target_link_libraries(sherpa-onnx-core
      axcl_rt
    )
  endif()
endif()

if(SHERPA_ONNX_ENABLE_ASCEND_NPU)
    target_include_directories(sherpa-onnx-core PRIVATE ${ASCEND_TOOLKIT_HOME}/include)
    target_link_libraries(sherpa-onnx-core
      -L${ASCEND_TOOLKIT_HOME}/lib64
      -lascendcl
    )
endif()

if(SHERPA_ONNX_ENABLE_QNN)
  target_include_directories(sherpa-onnx-core PRIVATE ${QNN_SDK_ROOT}/include/QNN)
endif()

if(SHERPA_ONNX_ENABLE_SPACEMIT)
  if(TARGET spacemit_ep)
    target_link_libraries(sherpa-onnx-core spacemit_ep)
  else()
    target_link_libraries(sherpa-onnx-core ${spacemit_ep_lib_files})
  endif()
endif()

if(TARGET onnxruntime)
  target_link_libraries(sherpa-onnx-core onnxruntime)
else()
  target_link_libraries(sherpa-onnx-core ${onnxruntime_lib_files})
endif()

if(NOT WIN32)
  target_link_libraries(sherpa-onnx-core -lm)
endif()

if(NOT BUILD_SHARED_LIBS AND APPLE)
  target_link_libraries(sherpa-onnx-core "-framework Foundation")
endif()

target_link_libraries(sherpa-onnx-core fstfar fst)

if(SHERPA_ONNX_ENABLE_TTS)
  target_link_libraries(sherpa-onnx-core
    piper_phonemize)
endif()

if(SHERPA_ONNX_ENABLE_CHECK)
  target_compile_definitions(sherpa-onnx-core PUBLIC SHERPA_ONNX_ENABLE_CHECK=1)

  if(SHERPA_ONNX_HAVE_EXECINFO_H)
    target_compile_definitions(sherpa-onnx-core PRIVATE SHERPA_ONNX_HAVE_EXECINFO_H=1)
  endif()

  if(SHERPA_ONNX_HAVE_CXXABI_H)
    target_compile_definitions(sherpa-onnx-core PRIVATE SHERPA_ONNX_HAVE_CXXABI_H=1)
  endif()
endif()

if(NOT BUILD_SHARED_LIBS AND CMAKE_SYSTEM_NAME STREQUAL Linux)
  # This is for linux arm32 and arm64
  target_link_libraries(sherpa-onnx-core -ldl)
endif()

if(NOT WIN32 AND NOT SHERPA_ONNX_ENABLE_WASM AND CMAKE_SYSTEM_NAME STREQUAL Linux)
  target_link_libraries(sherpa-onnx-core -pthread)
endif()

if(SHERPA_ONNX_ENABLE_BINARY)
  add_executable(sherpa-onnx sherpa-onnx.cc)
  add_executable(sherpa-onnx-keyword-spotter sherpa-onnx-keyword-spotter.cc)
  add_executable(sherpa-onnx-offline sherpa-onnx-offline.cc)
  add_executable(sherpa-onnx-offline-audio-tagging sherpa-onnx-offline-audio-tagging.cc)
  add_executable(sherpa-onnx-offline-denoiser sherpa-onnx-offline-denoiser.cc)
  add_executable(sherpa-onnx-offline-language-identification sherpa-onnx-offline-language-identification.cc)
  add_executable(sherpa-onnx-offline-parallel sherpa-onnx-offline-parallel.cc)
  add_executable(sherpa-onnx-offline-punctuation sherpa-onnx-offline-punctuation.cc)
  add_executable(sherpa-onnx-offline-source-separation sherpa-onnx-offline-source-separation.cc)
  add_executable(sherpa-onnx-online-denoiser sherpa-onnx-online-denoiser.cc)
  add_executable(sherpa-onnx-online-punctuation sherpa-onnx-online-punctuation.cc)
  add_executable(sherpa-onnx-version sherpa-onnx-version.cc version.cc)
  add_executable(sherpa-onnx-vad sherpa-onnx-vad.cc)

  add_executable(sherpa-onnx-vad-with-offline-asr sherpa-onnx-vad-with-offline-asr.cc)
  add_executable(sherpa-onnx-vad-with-online-asr sherpa-onnx-vad-with-online-asr.cc)

  if(SHERPA_ONNX_ENABLE_TTS)
    add_executable(sherpa-onnx-offline-tts sherpa-onnx-offline-tts.cc)
  endif()

  if(SHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION)
    add_executable(sherpa-onnx-offline-speaker-diarization sherpa-onnx-offline-speaker-diarization.cc)
  endif()

  set(main_exes
    sherpa-onnx
    sherpa-onnx-keyword-spotter
    sherpa-onnx-offline
    sherpa-onnx-offline-audio-tagging
    sherpa-onnx-offline-denoiser
    sherpa-onnx-offline-language-identification
    sherpa-onnx-offline-parallel
    sherpa-onnx-offline-punctuation
    sherpa-onnx-offline-source-separation
    sherpa-onnx-online-denoiser
    sherpa-onnx-online-punctuation
    sherpa-onnx-vad
    sherpa-onnx-vad-with-offline-asr
    sherpa-onnx-vad-with-online-asr
  )
  if(SHERPA_ONNX_ENABLE_TTS)
    list(APPEND main_exes
      sherpa-onnx-offline-tts
    )
  endif()

  if(SHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION)
    list(APPEND main_exes
      sherpa-onnx-offline-speaker-diarization
    )
  endif()

  foreach(exe IN LISTS main_exes)
    target_link_libraries(${exe} sherpa-onnx-core)
  endforeach()

  if(UNIX)
    foreach(exe IN LISTS main_exes)
      target_link_libraries(${exe} "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../lib")
      target_link_libraries(${exe} "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../../../sherpa_onnx/lib")

      if(SHERPA_ONNX_ENABLE_PYTHON)
        target_link_libraries(${exe} "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../lib/python${PYTHON_VERSION}/site-packages/sherpa_onnx/lib")
      elseif(SHERPA_ONNX_SPLIT_PYTHON_PACKAGE)
        foreach(ver in ITEMS 3.8 3.9 3.10 3.11 3.12 3.13 3.14)
          target_link_libraries(${exe} "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../lib/python${ver}/site-packages/sherpa_onnx/lib")
        endforeach()
      endif()
    endforeach()
  endif()
endif()

if(NOT BUILD_SHARED_LIBS)
  install(TARGETS sherpa-onnx-core DESTINATION lib)
endif()

if(SHERPA_ONNX_ENABLE_BINARY)
  install(
    TARGETS
      ${main_exes}
      sherpa-onnx-version
    DESTINATION
      bin
  )
endif()

if(SHERPA_ONNX_HAS_ALSA AND SHERPA_ONNX_ENABLE_BINARY)
  add_executable(sherpa-onnx-alsa sherpa-onnx-alsa.cc alsa.cc)
  add_executable(sherpa-onnx-alsa-offline sherpa-onnx-alsa-offline.cc alsa.cc)
  add_executable(sherpa-onnx-alsa-offline-audio-tagging sherpa-onnx-alsa-offline-audio-tagging.cc alsa.cc)
  add_executable(sherpa-onnx-alsa-offline-speaker-identification sherpa-onnx-alsa-offline-speaker-identification.cc alsa.cc)
  add_executable(sherpa-onnx-keyword-spotter-alsa sherpa-onnx-keyword-spotter-alsa.cc alsa.cc)
  add_executable(sherpa-onnx-vad-alsa sherpa-onnx-vad-alsa.cc alsa.cc)
  add_executable(sherpa-onnx-vad-alsa-offline-asr sherpa-onnx-vad-alsa-offline-asr.cc alsa.cc)

  if(SHERPA_ONNX_ENABLE_TTS)
    add_executable(sherpa-onnx-offline-tts-play-alsa sherpa-onnx-offline-tts-play-alsa.cc alsa-play.cc)
  endif()

  set(exes
    sherpa-onnx-alsa
    sherpa-onnx-alsa-offline
    sherpa-onnx-alsa-offline-speaker-identification
    sherpa-onnx-keyword-spotter-alsa
    sherpa-onnx-vad-alsa
    sherpa-onnx-vad-alsa-offline-asr
    sherpa-onnx-alsa-offline-audio-tagging
  )

  if(SHERPA_ONNX_ENABLE_TTS)
    list(APPEND exes
      sherpa-onnx-offline-tts-play-alsa
    )
  endif()

  #   # To fix the following error for Windows when building exe
  #   #  mismatch detected for 'RuntimeLibrary': value 'MT_StaticRelease' doesn't match value 'MD_Dynamic Release'

  foreach(exe IN LISTS exes)
    target_link_libraries(${exe} sherpa-onnx-core)
  endforeach()

  foreach(exe IN LISTS exes)
    if(DEFINED ENV{SHERPA_ONNX_ALSA_LIB_DIR})
      target_link_libraries(${exe} -L$ENV{SHERPA_ONNX_ALSA_LIB_DIR} -lasound)
    else()
      target_link_libraries(${exe} asound)
    endif()
  endforeach()

  if(UNIX)
    foreach(exe IN LISTS exes)
      target_link_libraries(${exe} "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../lib")
      target_link_libraries(${exe} "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../../../sherpa_onnx/lib")
    endforeach()

    if(SHERPA_ONNX_ENABLE_PYTHON)
      foreach(exe IN LISTS exes)
        target_link_libraries(${exe} "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../lib/python${PYTHON_VERSION}/site-packages/sherpa_onnx/lib")
      endforeach()
    elseif(SHERPA_ONNX_SPLIT_PYTHON_PACKAGE)
      foreach(exe IN LISTS exes)
        foreach(ver in ITEMS 3.8 3.9 3.10 3.11 3.12 3.13 3.14)
          target_link_libraries(${exe} "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../lib/python${ver}/site-packages/sherpa_onnx/lib")
        endforeach()
      endforeach()
    endif()
  endif()

  install(
    TARGETS ${exes}
    DESTINATION
      bin
  )
endif()

if(SHERPA_ONNX_ENABLE_PORTAUDIO AND SHERPA_ONNX_ENABLE_BINARY)
  if(SHERPA_ONNX_ENABLE_TTS)
    add_executable(sherpa-onnx-offline-tts-play
      sherpa-onnx-offline-tts-play.cc
      microphone.cc
    )
  endif()

  add_executable(sherpa-onnx-keyword-spotter-microphone
    sherpa-onnx-keyword-spotter-microphone.cc
    microphone.cc
  )

  add_executable(sherpa-onnx-microphone
    sherpa-onnx-microphone.cc
    microphone.cc
  )


  add_executable(sherpa-onnx-microphone-offline
    sherpa-onnx-microphone-offline.cc
    microphone.cc
  )

  add_executable(sherpa-onnx-vad-microphone
    sherpa-onnx-vad-microphone.cc
    microphone.cc
  )

  add_executable(sherpa-onnx-vad-microphone-simulated-streaming-asr
    sherpa-onnx-vad-microphone-simulated-streaming-asr.cc
    microphone.cc
  )

  add_executable(sherpa-onnx-vad-microphone-offline-asr
    sherpa-onnx-vad-microphone-offline-asr.cc
    microphone.cc
  )

  add_executable(sherpa-onnx-microphone-offline-speaker-identification
    sherpa-onnx-microphone-offline-speaker-identification.cc
    microphone.cc
  )

  add_executable(sherpa-onnx-microphone-offline-audio-tagging
    sherpa-onnx-microphone-offline-audio-tagging.cc
    microphone.cc
  )

  set(exes
    sherpa-onnx-keyword-spotter-microphone
    sherpa-onnx-microphone
    sherpa-onnx-microphone-offline
    sherpa-onnx-microphone-offline-audio-tagging
    sherpa-onnx-microphone-offline-speaker-identification
    sherpa-onnx-vad-microphone
    sherpa-onnx-vad-microphone-simulated-streaming-asr
    sherpa-onnx-vad-microphone-offline-asr
  )

  if(SHERPA_ONNX_ENABLE_TTS)
    list(APPEND exes
      sherpa-onnx-offline-tts-play
    )
  endif()

  foreach(exe IN LISTS exes)
    target_link_libraries(${exe} portaudio_static sherpa-onnx-core)
  endforeach()

  if(UNIX)
    foreach(exe IN LISTS exes)
      target_link_libraries(${exe} "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../lib")
      target_link_libraries(${exe} "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../../../sherpa_onnx/lib")
    endforeach()

    if(SHERPA_ONNX_ENABLE_PYTHON)
      foreach(exe IN LISTS exes)
        target_link_libraries(${exe} "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../lib/python${PYTHON_VERSION}/site-packages/sherpa_onnx/lib")
      endforeach()
    elseif(SHERPA_ONNX_SPLIT_PYTHON_PACKAGE)
      foreach(exe IN LISTS exes)
        foreach(ver in ITEMS 3.8 3.9 3.10 3.11 3.12 3.13 3.14)
          target_link_libraries(${exe} "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../lib/python${ver}/site-packages/sherpa_onnx/lib")
        endforeach()
      endforeach()
    endif()
  endif()

  install(
    TARGETS ${exes}
    DESTINATION
      bin
  )
endif()

if(SHERPA_ONNX_ENABLE_WEBSOCKET AND SHERPA_ONNX_ENABLE_BINARY)
  add_definitions(-DASIO_STANDALONE)
  add_definitions(-D_WEBSOCKETPP_CPP11_STL_)

  add_executable(sherpa-onnx-online-websocket-server
    online-websocket-server-impl.cc
    online-websocket-server.cc
  )
  target_link_libraries(sherpa-onnx-online-websocket-server sherpa-onnx-core)

  add_executable(sherpa-onnx-online-websocket-client
    online-websocket-client.cc
  )
  target_link_libraries(sherpa-onnx-online-websocket-client sherpa-onnx-core)

  if(UNIX)
    target_compile_options(sherpa-onnx-online-websocket-server PRIVATE -Wno-deprecated-declarations)

    target_compile_options(sherpa-onnx-online-websocket-client PRIVATE -Wno-deprecated-declarations)
  endif()

  # For offline websocket
  add_executable(sherpa-onnx-offline-websocket-server
    offline-websocket-server-impl.cc
    offline-websocket-server.cc
  )
  target_link_libraries(sherpa-onnx-offline-websocket-server sherpa-onnx-core)

  if(UNIX)
    target_compile_options(sherpa-onnx-offline-websocket-server PRIVATE -Wno-deprecated-declarations)
  endif()

  if(UNIX)
    target_link_libraries(sherpa-onnx-online-websocket-server "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../lib")
    target_link_libraries(sherpa-onnx-online-websocket-server "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../../../sherpa_onnx/lib")

    target_link_libraries(sherpa-onnx-online-websocket-client "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../lib")
    target_link_libraries(sherpa-onnx-online-websocket-client "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../../../sherpa_onnx/lib")

    target_link_libraries(sherpa-onnx-offline-websocket-server "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../lib")
    target_link_libraries(sherpa-onnx-offline-websocket-server "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../../../sherpa_onnx/lib")

    if(SHERPA_ONNX_ENABLE_PYTHON)
      target_link_libraries(sherpa-onnx-online-websocket-server "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../lib/python${PYTHON_VERSION}/site-packages/sherpa_onnx/lib")
      target_link_libraries(sherpa-onnx-online-websocket-client "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../lib/python${PYTHON_VERSION}/site-packages/sherpa_onnx/lib")
      target_link_libraries(sherpa-onnx-offline-websocket-server "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../lib/python${PYTHON_VERSION}/site-packages/sherpa_onnx/lib")
    elseif(SHERPA_ONNX_SPLIT_PYTHON_PACKAGE)
        foreach(ver in ITEMS 3.8 3.9 3.10 3.11 3.12 3.13 3.14)
          target_link_libraries(sherpa-onnx-online-websocket-server "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../lib/python${ver}/site-packages/sherpa_onnx/lib")
          target_link_libraries(sherpa-onnx-online-websocket-client "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../lib/python${ver}/site-packages/sherpa_onnx/lib")
          target_link_libraries(sherpa-onnx-offline-websocket-server "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../lib/python${ver}/site-packages/sherpa_onnx/lib")
        endforeach()
    endif()
  endif()

  install(
    TARGETS
      sherpa-onnx-online-websocket-server
      sherpa-onnx-online-websocket-client
      sherpa-onnx-offline-websocket-server
    DESTINATION
      bin
  )
endif()

if(SHERPA_ONNX_ENABLE_TESTS)
  set(sherpa_onnx_test_srcs
    cat-test.cc
    circular-buffer-test.cc
    context-graph-test.cc
    math-test.cc
    offline-paraformer-beam-search-decoder-test.cc
    offline-whisper-timestamp-rules-test.cc
    packed-sequence-test.cc
    pad-sequence-test.cc
    regex-lang-test.cc
    slice-test.cc
    stack-test.cc
    text-utils-test.cc
    text2token-test.cc
    transpose-test.cc
    unbind-test.cc
    utfcpp-test.cc
    wave-reader-test.cc
  )
  if(SHERPA_ONNX_ENABLE_TTS)
    list(APPEND sherpa_onnx_test_srcs
      sentence-piece-tokenizer-test.cc
      piper-phonemize-test.cc
    )
  endif()

  if(SHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION)
    list(APPEND sherpa_onnx_test_srcs
      fast-clustering-test.cc
      speaker-segmentation-test.cc
    )
  endif()

  list(APPEND sherpa_onnx_test_srcs
    speaker-embedding-manager-test.cc
  )

  function(sherpa_onnx_add_test source)
    get_filename_component(name ${source} NAME_WE)
    set(target_name ${name})
    add_executable(${target_name} "${source}")

    target_link_libraries(${target_name}
      PRIVATE
        gtest
        gtest_main
        sherpa-onnx-core
    )

    add_test(NAME "${target_name}"
      COMMAND
        $<TARGET_FILE:${target_name}>
    )
  endfunction()

  foreach(source IN LISTS sherpa_onnx_test_srcs)
    sherpa_onnx_add_test(${source})
  endforeach()
endif()

set(srcs_to_check)
foreach(s IN LISTS sources)
  list(APPEND srcs_to_check ${CMAKE_CURRENT_LIST_DIR}/${s})
endforeach()

# For clang-tidy
add_custom_target(
  clang-tidy-check
  clang-tidy -p ${CMAKE_BINARY_DIR}/compile_commands.json --config-file ${PROJECT_SOURCE_DIR}/.clang-tidy ${srcs_to_check}
  DEPENDS ${sources})

add_custom_target(check DEPENDS clang-tidy-check)
