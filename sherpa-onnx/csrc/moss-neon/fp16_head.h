// Output projection with FP16 operands and FP32 accumulation.
class F16Head {
 public:
  explicit F16Head(const OrtKernelInfo* raw) {
    const Ort::ConstKernelInfo info(raw);
    int constant = 0;
    auto weights = info.GetTensorConstantInput(1, &constant);
    const auto shape = weights.GetTensorTypeAndShapeInfo().GetShape();
    if (!constant || shape.size()!=2 || shape[0]<1 || shape[1]<8 || shape[1]%8) {
      throw std::invalid_argument("F16Head expects an immutable [N,K] FP16 projection with K divisible by 8");
    }
    n_ = shape[0];
    k_ = shape[1];
    if (!(getauxval(AT_HWCAP) & HWCAP_ASIMDFHM)) {
      throw std::runtime_error("F16Head requires ARM widening FP16 FMA");
    }
    int64_t precise = 0;
    if (auto* status = Ort::GetApi().KernelInfoGetAttribute_int64(raw, "fp32_activation", &precise)) {
      Ort::GetApi().ReleaseStatus(status);
    }
    fp32_activation_ = precise != 0;
  }

  OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
    return Guard([&] {
      const Ort::KernelContext ctx(raw);
      const auto activation = ctx.GetInput(0);
      const auto info = activation.GetTensorTypeAndShapeInfo();
      auto shape = info.GetShape();
      if (shape.empty() || size_t(shape.back())!=k_) {
        throw std::invalid_argument("F16Head input shape mismatch");
      }
      const size_t rows = info.GetElementCount()/k_;
      shape.back()=n_;
      auto output = ctx.GetOutput(0,shape);
      if (!rows) return;
      auto* y = output.GetTensorMutableData<float>();
      const auto* x = activation.GetTensorData<float>();
      const auto weight = ctx.GetInput(1);
      const auto* w = reinterpret_cast<const float16_t*>(weight.GetTensorData<Ort::Float16_t>());
      thread_local std::vector<float16_t> converted;
      if (!fp32_activation_) {
        converted.resize(rows*k_);
        for (size_t i=0; i<rows*k_; i+=8) {
          const auto v = vcombine_f16(vcvt_f16_f32(vld1q_f32(x+i)), vcvt_f16_f32(vld1q_f32(x+i+4)));
          vst1q_f16(converted.data()+i,v);
        }
      }
      const auto* half = converted.data();
      const size_t chunk = 128;
      const size_t chunks = (n_+chunk-1)/chunk;
      Parallel(ctx,rows*chunks,[&](size_t task) {
        const size_t row = task/chunks;
        const size_t col = (task%chunks)*chunk;
        for (size_t i=col; i<std::min(n_,col+chunk); ++i) {
          y[row*n_+i] = fp32_activation_ ? DotFloatHalf(x+row*k_, w+i*k_, k_) : DotHalf(half+row*k_, w+i*k_, k_);
        }
      });
    });
  }

 private:
  static float DotHalf(const float16_t* lhs, const float16_t* rhs, size_t count) {
    auto a = vdupq_n_f32(0), b = a, c = a, d = a;
    size_t k = 0;
    for (; k+16<=count; k+=16) {
      const auto x0 = vld1q_f16(lhs+k), x1 = vld1q_f16(lhs+k+8);
      const auto y0 = vld1q_f16(rhs+k), y1 = vld1q_f16(rhs+k+8);
      a = vfmlalq_low_f16(a,x0,y0);
      b = vfmlalq_high_f16(b,x0,y0);
      c = vfmlalq_low_f16(c,x1,y1);
      d = vfmlalq_high_f16(d,x1,y1);
    }
    if (k<count) {
      const auto x = vld1q_f16(lhs+k), y = vld1q_f16(rhs+k);
      a = vfmlalq_low_f16(a,x,y);
      b = vfmlalq_high_f16(b,x,y);
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(a,b),vaddq_f32(c,d)));
  }

  static float DotFloatHalf(const float* lhs, const float16_t* rhs, size_t count) {
    auto a = vdupq_n_f32(0), b = a, c = a, d = a;
    size_t k = 0;
    for (; k + 16 <= count; k += 16) {
      const auto first = vld1q_f16(rhs + k);
      const auto next = vld1q_f16(rhs + k + 8);
      a = vfmaq_f32(a, vld1q_f32(lhs + k), vcvt_f32_f16(vget_low_f16(first)));
      b = vfmaq_f32(b, vld1q_f32(lhs + k + 4), vcvt_high_f32_f16(first));
      c = vfmaq_f32(c, vld1q_f32(lhs + k + 8), vcvt_f32_f16(vget_low_f16(next)));
      d = vfmaq_f32(d, vld1q_f32(lhs + k + 12), vcvt_high_f32_f16(next));
    }
    if (k < count) {
      const auto value = vld1q_f16(rhs + k);
      a = vfmaq_f32(a, vld1q_f32(lhs + k), vcvt_f32_f16(vget_low_f16(value)));
      b = vfmaq_f32(b, vld1q_f32(lhs + k + 4), vcvt_high_f32_f16(value));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)));
  }

  size_t n_, k_;
  bool fp32_activation_ = false;
};

struct F16HeadOp : Ort::CustomOpBase<F16HeadOp, F16Head, true> {
  const char* GetName() const { return "F16Head"; }
  size_t GetInputTypeCount() const { return 2; }
  ONNXTensorElementDataType GetInputType(size_t i) const {
    return i==1 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  }
  size_t GetOutputTypeCount() const { return 1; }
  ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
  OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo* info, void** kernel) const noexcept {
    return Guard([&] { *kernel = new F16Head(info); });
  }
};

