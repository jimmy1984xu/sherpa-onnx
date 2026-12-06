class AppendKv {
 public:
  explicit AppendKv(const OrtKernelInfo*) {}

  OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
    return Guard([&] {
      const Ort::KernelContext ctx(raw);
      const auto past = ctx.GetInput(0);
      const auto next = ctx.GetInput(1);
      auto shape = past.GetTensorTypeAndShapeInfo().GetShape();
      const auto next_shape = next.GetTensorTypeAndShapeInfo().GetShape();
      if (shape.size() != 4 || shape[0] != 1 || shape[1] < 0 || shape[2] < 1 || shape[3] < 1 ||
          next_shape != std::vector<int64_t>{1, 1, shape[2], shape[3]}) {
        throw std::invalid_argument("AppendKv expects [1,S,H,D] and [1,1,H,D]");
      }
      const size_t row = shape[2] * shape[3];
      const size_t old_count = shape[1] * row;
      ++shape[1];
      auto* output = ctx.GetOutput(0, shape).GetTensorMutableData<float>();
      const auto* old = past.GetTensorData<float>();
      if (output != old && old_count > 0) std::copy_n(old, old_count, output);
      std::copy_n(next.GetTensorData<float>(), row, output + old_count);
    });
  }
};

class FrameEmbedding {
 public:
  explicit FrameEmbedding(const OrtKernelInfo* raw)
      : pad_(Ort::ConstKernelInfo(raw).GetAttribute<int64_t>("pad")) {
    const Ort::ConstKernelInfo info(raw);
    for (size_t i = 0; i < vocab_.size(); ++i) {
      int constant = 0;
      const auto shape = info.GetTensorConstantInput(i + 1, &constant).GetTensorTypeAndShapeInfo().GetShape();
      if (!constant || shape.size() != 2 || shape[0] < 1 || shape[1] != 768) {
        throw std::invalid_argument("FrameEmbedding expects constant [N,768] tables");
      }
      vocab_[i] = shape[0];
    }
  }

  OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
    return Guard([&] {
      const Ort::KernelContext ctx(raw);
      const auto ids = ctx.GetInput(0);
      if (ids.GetTensorTypeAndShapeInfo().GetShape() != std::vector<int64_t>{1, 1, 17}) {
        throw std::invalid_argument("FrameEmbedding expects one 17-token frame");
      }
      const auto* tokens = ids.GetTensorData<int32_t>();
      auto* output = ctx.GetOutput(0, std::vector<int64_t>{1, 1, 768}).GetTensorMutableData<float>();
      for (size_t i = 0; i < vocab_.size(); ++i) {
        const auto token = tokens[i];
        if (i && token == pad_) continue;
        if (token < 0 || token >= vocab_[i]) throw std::invalid_argument("FrameEmbedding token outside vocabulary");
        const auto* row = ctx.GetInput(i + 1).GetTensorData<float>() + size_t(token) * 768;
        if (i == 0) {
          std::copy_n(row, 768, output);
        } else {
          for (size_t j = 0; j < 768; j += 4) vst1q_f32(output + j, vaddq_f32(vld1q_f32(output + j), vld1q_f32(row + j)));
        }
      }
    });
  }

 private:
  int64_t pad_;
  std::array<int64_t, 17> vocab_{};
};

struct AppendKvOp : Ort::CustomOpBase<AppendKvOp, AppendKv, true> {
  const char* GetName() const { return "AppendKv"; }
  size_t GetInputTypeCount() const { return 2; }
  ONNXTensorElementDataType GetInputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
  size_t GetOutputTypeCount() const { return 1; }
  ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
  OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo* info, void** kernel) const noexcept {
    return Guard([&] { *kernel = new AppendKv(info); });
  }
};

struct FrameEmbeddingOp : Ort::CustomOpBase<FrameEmbeddingOp, FrameEmbedding, true> {
  const char* GetName() const { return "FrameEmbedding"; }
  size_t GetInputTypeCount() const { return 18; }
  ONNXTensorElementDataType GetInputType(size_t i) const {
    return i == 0 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  }
  size_t GetOutputTypeCount() const { return 1; }
  ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
  OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo* info, void** kernel) const noexcept {
    return Guard([&] { *kernel = new FrameEmbedding(info); });
  }
};
