#if MALI_SCORE_TRACE
    if(count==0)for(int i=l;i<@VOCAB@;i+=WG)TRACE_PTR(out)[i]=logits[i];
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
#endif
    if (l == 0) {
      int y = indices[0], skip = 0;
      for (int i = 1; i < 5; ++i)
        if (logits[@VOCAB@ + i] > logits[@VOCAB@ + skip])
          skip = i;
