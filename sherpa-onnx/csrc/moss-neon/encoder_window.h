// Included inside the custom-operator translation unit.
class WindowAttention {
  friend class CodecAttention;

 public:
  explicit WindowAttention(const OrtKernelInfo* raw)
      : context_(Ort::ConstKernelInfo(raw).GetAttribute<int64_t>("context")),
        block_(Ort::ConstKernelInfo(raw).GetAttribute<int64_t>("block")),
        batch_heads_(BatchHeads(raw)),
        matmul_(CreateMatMul(raw)), softmax_(CreateSoftmax(raw)) {
    if (context_ <= 0 || block_ <= 0 || block_ > 512) {
      throw std::invalid_argument("invalid encoder attention window");
    }
  }

  OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
    return Guard([&] {
      const Ort::KernelContext ctx(raw);
      const auto q = ctx.GetInput(0);
      const auto k = ctx.GetInput(1);
      const auto v = ctx.GetInput(2);
      const auto length = ctx.GetInput(3);
      const auto shape = q.GetTensorTypeAndShapeInfo().GetShape();
      const auto key_shape = k.GetTensorTypeAndShapeInfo().GetShape();
      const auto val_shape = v.GetTensorTypeAndShapeInfo().GetShape();
      if (shape.size()!=4 || shape != val_shape || shape[0]<1 || shape[1]<1 ||
          shape[2]<1 || shape[3]<1 ||
          key_shape != std::vector<int64_t>{shape[0],shape[1],shape[3],shape[2]} ||
          length.GetTensorTypeAndShapeInfo().GetElementCount() != size_t(shape[0])) {
        throw std::invalid_argument("WindowAttention expects Q/V [B,H,S,D], K [B,H,D,S]");
      }

      const auto* qp = q.GetTensorData<float>();
      const auto* kp = k.GetTensorData<float>();
      const auto* vp = v.GetTensorData<float>();
      const auto* lengths = length.GetTensorData<int64_t>();
      auto output = ctx.GetOutput(0, shape);
      auto* out = output.GetTensorMutableData<float>();
      const int64_t seq = shape[2];
      const int64_t dim = shape[3];
      // A tile reuses the union of the original causal windows for its queries.
      // Native CPU MatMul and Softmax keep FP32 throughout; no score tensor
      // exceeds block * (context + block - 1) elements per head.
      for (int64_t b = 0; b < shape[0]; ++b) {
        const int64_t valid = std::clamp<int64_t>(lengths[b], 0, seq);
        const int64_t heads = batch_heads_ ? shape[1] : 1;
        for (int64_t h = 0; h < shape[1]; h += heads) {
          const size_t base = size_t(b*shape[1]+h)*seq*dim;
          ComputeGroup(raw, qp+base, kp+base, vp+base, out+base, heads, seq, dim, valid);
        }
      }
    });
  }

 private:
  static bool BatchHeads(const OrtKernelInfo* info) {
    int64_t value = 0;
    auto* status = Ort::GetApi().KernelInfoGetAttribute_int64(info, "batch_heads", &value);
    if (status) Ort::GetApi().ReleaseStatus(status);
    return value != 0;
  }

  static Ort::Op CreateMatMul(const OrtKernelInfo* info) {
    const char* key[] = {"T"};
    const ONNXTensorElementDataType fp[] = {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT};
    return Ort::Op::Create(info, "MatMul", "", 13, key, fp, 1, nullptr, 0, 2, 1);
  }

  static Ort::Op CreateSoftmax(const OrtKernelInfo* info) {
    const char* key[] = {"T"};
    const ONNXTensorElementDataType fp[] = {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT};
    const int64_t axis = -1;
    const Ort::OpAttr attr("axis", &axis, 1, ORT_OP_ATTR_INT);
    return Ort::Op::Create(info, "Softmax", "", 13, key, fp, 1, &attr, 1, 1, 1);
  }

  static Ort::Value View(const float* values, int64_t heads, int64_t m, int64_t n) {
    const int64_t dims[] = {heads,m,n};
    static const auto memory = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    return Ort::Value::CreateTensor<float>(memory, const_cast<float*>(values), size_t(heads*m*n),
                                          heads == 1 ? dims+1 : dims, heads == 1 ? 2 : 3);
  }

  void ComputeGroup(OrtKernelContext* raw, const float* q, const float* k, const float* v,
                    float* output, int64_t heads, int64_t seq, int64_t dim, int64_t valid) {
    thread_local std::vector<float> queries;
    thread_local std::vector<float> keys;
    thread_local std::vector<float> values;
    thread_local std::vector<float> scores;
    thread_local std::vector<float> probabilities;
    thread_local std::vector<float> output_tile;
    for (int64_t t = 0; t < seq; t += block_) {
      const int64_t rows = std::min(block_, seq-t);
      const int64_t first = std::max<int64_t>(0,t-context_+1);
      const int64_t last = std::min(valid,t+rows);
      const int64_t cols = last-first;
      if (cols <= 0) {
        for (int64_t h = 0; h < heads; ++h) std::fill_n(output+(h*seq+t)*dim, rows*dim, 0.f);
        continue;
      }
      keys.resize(heads*dim*cols);
      scores.resize(heads*rows*cols);
      probabilities.resize(heads*rows*cols);
      const float* q_tile = q+t*dim;
      const float* v_tile = v+first*dim;
      float* o_tile = output+t*dim;
      if (heads > 1) {
        queries.resize(heads*rows*dim);
        values.resize(heads*cols*dim);
        output_tile.resize(heads*rows*dim);
        q_tile = queries.data();
        v_tile = values.data();
        o_tile = output_tile.data();
      }
      for (int64_t h = 0; h < heads; ++h) {
        for (int64_t c = 0; c < dim; ++c) {
          std::copy_n(k+(h*dim+c)*seq+first, cols, keys.data()+(h*dim+c)*cols);
        }
        if (heads > 1) {
          std::copy_n(q+(h*seq+t)*dim, rows*dim, queries.data()+h*rows*dim);
          std::copy_n(v+(h*seq+first)*dim, cols*dim, values.data()+h*cols*dim);
        }
      }
      Ort::Value qk_inputs[] = {View(q_tile,heads,rows,dim), View(keys.data(),heads,dim,cols)};
      auto logits = View(scores.data(),heads,rows,cols);
      matmul_.Invoke(raw, qk_inputs, 2, &logits, 1);

      const float excluded = -std::numeric_limits<float>::infinity();
      for (int64_t h = 0; h < heads; ++h) {
        for (int64_t i = 0; i < rows; ++i) {
          const int64_t from = std::clamp<int64_t>(t+i-context_+1-first,0,cols);
          const int64_t to = std::min(last,t+i+1)-first;
          auto* row = scores.data()+(h*rows+i)*cols;
          if (from >= to) {
            std::fill_n(row, cols, 0.f);
          } else {
            std::fill(row, row+from, excluded);
            std::fill(row+to, row+cols, excluded);
          }
        }
      }
      auto probs = View(probabilities.data(),heads,rows,cols);
      softmax_.Invoke(raw,&logits,1,&probs,1);
      for (int64_t h = 0; h < heads; ++h) {
        for (int64_t i = std::max<int64_t>(0, valid+context_-1-t); i < rows; ++i) {
          std::fill_n(probabilities.data()+(h*rows+i)*cols, cols, 0.f);
        }
      }

      Ort::Value av_inputs[] = {std::move(probs), View(v_tile,heads,cols,dim)};
      auto tile = View(o_tile,heads,rows,dim);
      matmul_.Invoke(raw,av_inputs,2,&tile,1);
      if (heads > 1) {
        for (int64_t h = 0; h < heads; ++h) {
          std::copy_n(o_tile+h*rows*dim, rows*dim, output+(h*seq+t)*dim);
        }
      }
    }
  }

  int64_t context_, block_;
  bool batch_heads_;
  Ort::Op matmul_, softmax_;
};

struct WindowAttentionOp : Ort::CustomOpBase<WindowAttentionOp, WindowAttention, true> {
  const char* GetName() const { return "WindowAttention"; }
  size_t GetInputTypeCount() const { return 4; }
  ONNXTensorElementDataType GetInputType(size_t i) const {
    return i == 3 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  }
  size_t GetOutputTypeCount() const { return 1; }
  ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
  OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo* info, void** kernel) const noexcept {
    return Guard([&] { *kernel = new WindowAttention(info); });
  }
};

