    if (l == 0) {
      int y = indices[0], skip = 0;
      for (int i = 1; i < 5; ++i)
        if (duration_logits[i] > duration_logits[skip])
          skip = i;
