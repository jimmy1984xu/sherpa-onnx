    float score_sum=0;
    for(int i=l;i<@VOCAB@;i+=WG) score_sum+=exp(logits[i]-best[0]);
    sums[l]=score_sum;
