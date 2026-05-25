# Prefill Window Expert Demand Summary

## 1) Window-size concentration
- ws=16, th=0.0: avg_top2_share=0.4266, avg_entropy=2.7911, high_ratio=0.0164
- ws=16, th=0.5: avg_top2_share=0.4289, avg_entropy=2.7860, high_ratio=0.0164
- ws=16, th=0.7: avg_top2_share=0.4377, avg_entropy=2.7640, high_ratio=0.0246
- ws=32, th=0.0: avg_top2_share=0.3862, avg_entropy=2.8770, high_ratio=0.0000
- ws=32, th=0.5: avg_top2_share=0.3875, avg_entropy=2.8748, high_ratio=0.0000
- ws=32, th=0.7: avg_top2_share=0.3932, avg_entropy=2.8655, high_ratio=0.0000
- ws=64, th=0.0: avg_top2_share=0.3862, avg_entropy=2.8770, high_ratio=0.0000
- ws=64, th=0.5: avg_top2_share=0.3875, avg_entropy=2.8748, high_ratio=0.0000
- ws=64, th=0.7: avg_top2_share=0.3932, avg_entropy=2.8655, high_ratio=0.0000

## 2) Layer-group reuse
- lgs=1 (th=0.5): avg_reuse_score=0.3869, high_ratio=0.0082
- lgs=2 (th=0.5): avg_reuse_score=0.3333, high_ratio=0.0000
- lgs=4 (th=0.5): avg_reuse_score=0.3094, high_ratio=0.0000

## 3) Confidence threshold effect on quality
- th=0.0: avg_cosine=0.9877, high_ratio=0.0082
- th=0.5: avg_cosine=0.9872, high_ratio=0.0082
- th=0.7: avg_cosine=0.9859, high_ratio=0.0123

## 4) Top 10 reusable groups (ws=32, lgs=2, th=0.5)
- d=1 w=0 g=10 reuse=0.3814 top2=0.4072 cos=0.9945
- d=2 w=0 g=10 reuse=0.3796 top2=0.4052 cos=0.9945
- d=1 w=0 g=0 reuse=0.3757 top2=0.3934 cos=0.9931
- d=1 w=0 g=3 reuse=0.3605 top2=0.3781 cos=0.9950
- d=2 w=0 g=3 reuse=0.3567 top2=0.3752 cos=0.9915
- d=1 w=0 g=6 reuse=0.3559 top2=0.3639 cos=0.9953
- d=2 w=0 g=6 reuse=0.3496 top2=0.3597 cos=0.9968
- d=2 w=0 g=1 reuse=0.3326 top2=0.3477 cos=0.9961
- d=2 w=0 g=11 reuse=0.3313 top2=0.3558 cos=0.9966
- d=1 w=0 g=1 reuse=0.3305 top2=0.3445 cos=0.9970

## 5) Bottom 10 dispersed groups (ws=32, lgs=2, th=0.5)
- d=1 w=0 g=15 reuse=0.2500 top2=0.2919 ent=2.9807
- d=2 w=0 g=5 reuse=0.2815 top2=0.2903 ent=2.9849
- d=2 w=0 g=12 reuse=0.2828 top2=0.3079 ent=2.9798
- d=1 w=0 g=5 reuse=0.2851 top2=0.2918 ent=2.9819
- d=1 w=0 g=12 reuse=0.2906 top2=0.3169 ent=2.9785
- d=1 w=0 g=9 reuse=0.2928 top2=0.3029 ent=2.9708
- d=1 w=0 g=7 reuse=0.2954 top2=0.3027 ent=2.9741
- d=2 w=0 g=13 reuse=0.2958 top2=0.3197 ent=2.9375
- d=2 w=0 g=7 reuse=0.3023 top2=0.3093 ent=2.9666
- d=2 w=0 g=2 reuse=0.3117 top2=0.3240 ent=2.9694

## 6) Final recommendation
- predictor supports window/group aggregation (stable non-trivial reuse + non-trivial pred-real similarity).
- recommended default for next simulation: window_size=16, layer_group_size=1 (th=0.5), avg_reuse=0.4063, avg_cosine=0.9841.
