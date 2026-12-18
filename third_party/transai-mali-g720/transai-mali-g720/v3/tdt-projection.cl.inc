    float v = -INFINITY;
    float lane_sum = 0.0f;
    int index = 2147483647;
    for (int o = l; o < @OUT@; o += WG) {
      int value = dot640(w, OUT_W, @PAD@, o, q0, z0[0], OUT_SUM);
      float r = convert_float(value) * (s0[0] * pf(w, OUT_S, o)) + pf(w, OUT_B, o);
      if (!isfinite(r)) atomic_or(out, 4);
      if (debug_mode && steps == 0) debug[5 * H + o] = r;
      if (o < @VOCAB@) {
        float m = fmax(v, r);
        lane_sum = lane_sum * exp(v-m) + exp(r-m);
#if MALI_SCORE_TRACE
        if (count == 0) TRACE_PTR(out)[o] = r;
#endif
        if (r > v || (r == v && o < index)) { v = r; index = o; }
      } else duration_logits[o - @VOCAB@] = r;
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
