class StepAttention {
 public:
  explicit StepAttention(const OrtKernelInfo* info)
      : scale_(Ort::ConstKernelInfo(info).GetAttribute<float>("scale")) {}

  OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
    return Guard([&] {
      const Ort::KernelContext ctx(raw);
      const auto query = ctx.GetInput(0);
      const auto key = ctx.GetInput(1);
      const auto value = ctx.GetInput(2);
      const auto qshape = query.GetTensorTypeAndShapeInfo().GetShape();
      const auto shape = key.GetTensorTypeAndShapeInfo().GetShape();
      const auto vshape = value.GetTensorTypeAndShapeInfo().GetShape();
      if (shape.size() != 4 || shape != vshape || shape[0] != 1 || shape[1] < 1 ||
          shape[3] != 64 || qshape != std::vector<int64_t>{1, shape[2], 1, 64}) {
        throw std::invalid_argument("StepAttention expects one query and [1,S,H,64] caches");
      }
      const size_t positions = shape[1];
      const size_t heads = shape[2];
      const size_t stride = heads * 64;
      const auto* q = query.GetTensorData<float>();
      const auto* k = key.GetTensorData<float>();
      const auto* v = value.GetTensorData<float>();
      auto* output = ctx.GetOutput(0, qshape).GetTensorMutableData<float>();
      const size_t tasks = positions >= 48 ? std::min<size_t>(4, heads) : 1;
      Parallel(ctx, tasks, [&](size_t task) {
        thread_local std::vector<float> weights;
        weights.resize(positions);
        for (size_t head = task * heads / tasks; head < (task + 1) * heads / tasks; ++head) {
          const size_t base = head * 64;
          float largest = -std::numeric_limits<float>::infinity();
          for (size_t i = 0; i < positions; ++i) {
            weights[i] = scale_ * Dot64(q + base, k + base + i * stride);
            largest = std::max(largest, weights[i]);
          }
          float divisor = 0.f;
          for (float& weight : weights) {
            weight = std::exp(weight - largest);
            divisor += weight;
          }
          float totals[64] = {};
          for (size_t i = 0; i < positions; ++i) {
            const auto* row = v + base + i * stride;
            const float weight = weights[i] / divisor;
            for (size_t j = 0; j < 64; j += 4) {
              vst1q_f32(totals + j, vfmaq_n_f32(vld1q_f32(totals + j), vld1q_f32(row + j), weight));
            }
          }
          std::copy_n(totals, 64, output + base);
        }
      });
    });
  }

 private:
  static float Dot64(const float* q, const float* k) {
    auto a = vdupq_n_f32(0), b = a, c = a, d = a;
    for (size_t i = 0; i < 64; i += 16) {
      a = vfmaq_f32(a, vld1q_f32(q + i), vld1q_f32(k + i));
      b = vfmaq_f32(b, vld1q_f32(q + i + 4), vld1q_f32(k + i + 4));
      c = vfmaq_f32(c, vld1q_f32(q + i + 8), vld1q_f32(k + i + 8));
      d = vfmaq_f32(d, vld1q_f32(q + i + 12), vld1q_f32(k + i + 12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)));
  }

  float scale_;
};

class CodecAttention {
 public:
  explicit CodecAttention(const OrtKernelInfo* raw)
      : context_(Ort::ConstKernelInfo(raw).GetAttribute<int64_t>("context")),
        key_scale_(Ort::ConstKernelInfo(raw).GetAttribute<float>("key_scale")),
        qk_(TransposeMatMul(raw)), av_(WindowAttention::CreateMatMul(raw)),
        softmax_(WindowAttention::CreateSoftmax(raw)) {
    if (context_ < 1) throw std::invalid_argument("Invalid codec attention window");
  }

  OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
    return Guard([&] {
      const Ort::KernelContext ctx(raw);
      const auto query = ctx.GetInput(0);
      const auto key = ctx.GetInput(1);
      const auto value = ctx.GetInput(2);
      const auto query_pos = ctx.GetInput(3);
      const auto key_pos = ctx.GetInput(4);
      int64_t context = context_;
      if (ctx.GetInputCount() == 6) {
        const auto limit = ctx.GetInput(5);
        if (limit.GetTensorTypeAndShapeInfo().GetElementCount() != 1) {
          throw std::invalid_argument("Codec attention limit must be scalar");
        }
        const auto cap = limit.GetTensorData<int32_t>()[0];
        if (cap > 0) context = std::min<int64_t>(context, cap);
      }
      const auto qshape = query.GetTensorTypeAndShapeInfo().GetShape();
      const auto shape = key.GetTensorTypeAndShapeInfo().GetShape();
      if (shape.size() != 4 || qshape.size() != 4 || shape != value.GetTensorTypeAndShapeInfo().GetShape() ||
          shape[0] != 1 || qshape[0] != 1 || shape[1] != qshape[1] || shape[3] != qshape[3] ||
          qshape[2] < 1 || shape[2] < qshape[2] ||
          query_pos.GetTensorTypeAndShapeInfo().GetElementCount() != size_t(qshape[2]) ||
          key_pos.GetTensorTypeAndShapeInfo().GetElementCount() != size_t(shape[2])) {
        throw std::invalid_argument("CodecAttention expects [1,H,S,D] tensors and matching positions");
      }
      const auto* query_index = query_pos.GetTensorData<int64_t>();
      const auto* key_index = key_pos.GetTensorData<int64_t>();
      if (query_index[0] < 0 || !std::is_sorted(query_index, query_index + qshape[2]) ||
          !std::is_sorted(key_index, key_index + shape[2])) {
        throw std::invalid_argument("CodecAttention expects sorted positions");
      }
      const int64_t heads = shape[1], keys = shape[2], dim = shape[3];
      const int64_t queries = qshape[2];
      const auto* q = query.GetTensorData<float>();
      const auto* k = key.GetTensorData<float>();
      const auto* v = value.GetTensorData<float>();
      auto* output = ctx.GetOutput(0, qshape).GetTensorMutableData<float>();
      thread_local std::vector<float> q_tile, k_tile, v_tile, logits, probs, pcm_tile;
      constexpr int64_t block = 128;
      for (int64_t start = 0; start < queries; start += block) {
        const auto rows = std::min(block, queries - start);
        const auto* lower = std::lower_bound(key_index, key_index + keys,
                                             std::max<int64_t>(0, query_index[start] - context + 1));
        const auto* upper = std::upper_bound(lower, key_index + keys, query_index[start + rows - 1]);
        const auto first = lower - key_index;
        const auto cols = upper - lower;
        if (cols == 0) throw std::invalid_argument("CodecAttention has no valid keys");
        k_tile.resize(heads * cols * dim);
        v_tile.resize(heads * cols * dim);
        logits.resize(heads * rows * cols);
        probs.resize(heads * rows * cols);
        if (rows < queries) {
          q_tile.resize(heads * rows * dim);
          pcm_tile.resize(heads * rows * dim);
        }
        for (int64_t h = 0; h < heads; ++h) {
          const auto* source = k + (h * keys + first) * dim;
          auto* target = k_tile.data() + h * cols * dim;
          for (int64_t j = 0; j < cols * dim; ++j) target[j] = key_scale_ * source[j];
          std::copy_n(v + (h * keys + first) * dim, cols * dim, v_tile.data() + h * cols * dim);
          if (rows < queries) {
            std::copy_n(q + (h * queries + start) * dim, rows * dim, q_tile.data() + h * rows * dim);
          }
        }
        using Window = WindowAttention;
        Ort::Value qk_inputs[] = {Window::View(rows == queries ? q : q_tile.data(), heads, rows, dim),
                                  Window::View(k_tile.data(), heads, cols, dim)};
        auto scores = Window::View(logits.data(), heads, rows, cols);
        qk_.Invoke(raw, qk_inputs, 2, &scores, 1);
        for (int64_t row = 0; row < rows; ++row) {
          const auto current = query_index[start + row];
          const auto from = std::lower_bound(lower, upper, std::max<int64_t>(0, current - context + 1)) - lower;
          const auto to = std::upper_bound(lower + from, upper, current) - lower;
          if (from == to) throw std::invalid_argument("CodecAttention has a fully masked query");
          const auto excluded = -std::numeric_limits<float>::infinity();
          for (int64_t h = 0; h < heads; ++h) {
            auto* p = logits.data() + (h * rows + row) * cols;
            std::fill(p, p + from, excluded);
            std::fill(p + to, p + cols, excluded);
          }
        }
        auto weights = Window::View(probs.data(), heads, rows, cols);
        softmax_.Invoke(raw, &scores, 1, &weights, 1);
        Ort::Value av_inputs[] = {std::move(weights), Window::View(v_tile.data(), heads, cols, dim)};
        auto tile = Window::View(rows == queries ? output : pcm_tile.data(), heads, rows, dim);
        av_.Invoke(raw, av_inputs, 2, &tile, 1);
        if (rows < queries) {
          for (int64_t h = 0; h < heads; ++h) {
            std::copy_n(pcm_tile.data() + h * rows * dim, rows * dim, output + (h * queries + start) * dim);
          }
        }
      }
    });
  }

 private:
  static Ort::Op TransposeMatMul(const OrtKernelInfo* info) {
    const char* names[] = {"T"};
    const ONNXTensorElementDataType types[] = {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT};
    const int64_t transpose = 1;
    const Ort::OpAttr attr("transB", &transpose, 1, ORT_OP_ATTR_INT);
    return Ort::Op::Create(info, "FusedMatMul", "com.microsoft", 1, names, types, 1, &attr, 1, 2, 1);
  }

  int64_t context_;
  float key_scale_;
  Ort::Op qk_, av_, softmax_;
};

struct StepAttentionOp : Ort::CustomOpBase<StepAttentionOp, StepAttention, true> {
  const char* GetName() const { return "StepAttention"; }
  size_t GetInputTypeCount() const { return 3; }
  ONNXTensorElementDataType GetInputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
  size_t GetOutputTypeCount() const { return 1; }
  ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
  OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo* info, void** kernel) const noexcept {
    return Guard([&] { *kernel = new StepAttention(info); });
  }
};

struct CodecAttentionOp : Ort::CustomOpBase<CodecAttentionOp, CodecAttention, true> {
  const char* GetName() const { return "CodecAttention"; }
  size_t GetInputTypeCount() const { return 5; }
  ONNXTensorElementDataType GetInputType(size_t index) const {
    return index < 3 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT : ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  }
  size_t GetOutputTypeCount() const { return 1; }
  ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
  OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo* info, void** kernel) const noexcept {
    return Guard([&] { *kernel = new CodecAttention(info); });
  }
};

struct CodecAttentionLimitOp : Ort::CustomOpBase<CodecAttentionLimitOp, CodecAttention, true> {
  const char* GetName() const { return "CodecAttentionLimit"; }
  size_t GetInputTypeCount() const { return 6; }
  ONNXTensorElementDataType GetInputType(size_t index) const {
    if (index == 5) return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
    return index < 3 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT : ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  }
  size_t GetOutputTypeCount() const { return 1; }
  ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
  OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo* info, void** kernel) const noexcept {
    return Guard([&] { *kernel = new CodecAttention(info); });
  }
};
