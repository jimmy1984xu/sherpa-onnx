class NucleusSample {
 public:
  explicit NucleusSample(const OrtKernelInfo* info)
      : top_p_(Ort::ConstKernelInfo(info).GetAttribute<float>("top_p")) {
    if (!(top_p_ > 0.f && top_p_ < 1.f)) throw std::invalid_argument("Invalid nucleus probability");
  }

  OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
    return Guard([&] {
      const Ort::KernelContext ctx(raw);
      const auto scores = ctx.GetInput(0);
      const auto indices = ctx.GetInput(1);
      const auto random = ctx.GetInput(2);
      const auto shape = scores.GetTensorTypeAndShapeInfo().GetShape();
      if (shape != std::vector<int64_t>{1, 25} || indices.GetTensorTypeAndShapeInfo().GetShape() != shape ||
          random.GetTensorTypeAndShapeInfo().GetElementCount() != 1) {
        throw std::invalid_argument("NucleusSample expects one set of 25 sorted candidates");
      }
      const auto* score = scores.GetTensorData<float>();
      const auto* index = indices.GetTensorData<int64_t>();
      const float u = random.GetTensorData<float>()[0];  // Clamped by the source graph.
      float weights[25];
      float sum = 0.f;
      for (int i = 0; i < 25; ++i) {
        weights[i] = std::exp(score[i] - score[0]);
        sum += weights[i];
      }
      const float inv_sum = 1.f / sum;
      float prefix = 0.f;
      float retained_sum = 0.f;
      for (float& weight : weights) {
        const float probability = weight * inv_sum;
        prefix += probability;
        if (prefix - probability < top_p_) retained_sum += weight;
        else weight = 0.f;
      }
      const float inv_retained = 1.f / retained_sum;
      prefix = 0.f;
      int selected = 0;
      for (const float weight : weights) {
        prefix += weight * inv_retained;
        selected += prefix < u;
      }
      ctx.GetOutput(0, std::vector<int64_t>{1}).GetTensorMutableData<int64_t>()[0] = index[std::min(selected, 24)];
    });
  }

 private:
  float top_p_;
};

struct NucleusSampleOp : Ort::CustomOpBase<NucleusSampleOp, NucleusSample, true> {
  const char* GetName() const { return "NucleusSample"; }
  size_t GetInputTypeCount() const { return 3; }
  ONNXTensorElementDataType GetInputType(size_t i) const {
    return i == 1 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  }
  size_t GetOutputTypeCount() const { return 1; }
  ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64; }
  OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo* info, void** kernel) const noexcept {
    return Guard([&] { *kernel = new NucleusSample(info); });
  }
};
