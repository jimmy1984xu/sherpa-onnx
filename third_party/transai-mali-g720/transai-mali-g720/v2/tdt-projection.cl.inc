    for (int o = l; o < @OUT@; o += WG) {
      int v = dot640(w, OUT_W, @PAD@, o, q0, z0[0], OUT_SUM);
      logits[o] =
          convert_float(v) * (s0[0] * pf(w, OUT_S, o)) + pf(w, OUT_B, o);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int o = l; o < @OUT@; o += WG) {
      float r = logits[o];
      if (!isfinite(r))
        atomic_or(out, 4);
      if (debug_mode && steps == 0)
        debug[5 * H + o] = r;
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    float v = -INFINITY;
    int index = 2147483647;
    for (int i = l; i < @VOCAB@; i += WG)
      if (logits[i] > v || (logits[i] == v && i < index)) {
        v = logits[i];
        index = i;
      }
