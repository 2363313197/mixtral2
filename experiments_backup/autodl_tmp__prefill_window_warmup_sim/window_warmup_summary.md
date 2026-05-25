# Window Warmup Summary

## cache_capacity=8
- th=0.0: no_warmup demand=22754, window demand=13891, token_pref demand=5347, oracle_window demand=13630
  hit_rate no=0.0000, window=0.3895, token=0.7650, oracle=0.4010
  wasted ratio window=0.6105, token=0.2325, cost window=16669.20, token=6401.60
- th=0.4: no_warmup demand=22754, window demand=18744, token_pref demand=5347, oracle_window demand=18703
  hit_rate no=0.0000, window=0.1762, token=0.7650, oracle=0.1780
  wasted ratio window=0.5535, token=0.2325, cost window=19738.00, token=6401.60
- th=0.6: no_warmup demand=22754, window demand=22621, token_pref demand=5347, oracle_window demand=22621
  hit_rate no=0.0000, window=0.0058, token=0.7650, oracle=0.0058
  wasted ratio window=0.4009, token=0.2325, cost window=22638.80, token=6401.60
## cache_capacity=16
- th=0.0: no_warmup demand=22754, window demand=13891, token_pref demand=5347, oracle_window demand=13630
  hit_rate no=0.0000, window=0.3895, token=0.7650, oracle=0.4010
  wasted ratio window=0.6105, token=0.2325, cost window=16669.20, token=6401.60
- th=0.4: no_warmup demand=22754, window demand=18744, token_pref demand=5347, oracle_window demand=18703
  hit_rate no=0.0000, window=0.1762, token=0.7650, oracle=0.1780
  wasted ratio window=0.5535, token=0.2325, cost window=19738.00, token=6401.60
- th=0.6: no_warmup demand=22754, window demand=22621, token_pref demand=5347, oracle_window demand=22621
  hit_rate no=0.0000, window=0.0058, token=0.7650, oracle=0.0058
  wasted ratio window=0.4009, token=0.2325, cost window=22638.80, token=6401.60
## cache_capacity=32
- th=0.0: no_warmup demand=22754, window demand=13891, token_pref demand=5347, oracle_window demand=13630
  hit_rate no=0.0000, window=0.3895, token=0.7650, oracle=0.4010
  wasted ratio window=0.6105, token=0.2325, cost window=16669.20, token=6401.60
- th=0.4: no_warmup demand=22754, window demand=18744, token_pref demand=5347, oracle_window demand=18703
  hit_rate no=0.0000, window=0.1762, token=0.7650, oracle=0.1780
  wasted ratio window=0.5535, token=0.2325, cost window=19738.00, token=6401.60
- th=0.6: no_warmup demand=22754, window demand=22621, token_pref demand=5347, oracle_window demand=22621
  hit_rate no=0.0000, window=0.0058, token=0.7650, oracle=0.0058
  wasted ratio window=0.4009, token=0.2325, cost window=22638.80, token=6401.60
## cache_capacity=64
- th=0.0: no_warmup demand=14630, window demand=13891, token_pref demand=5277, oracle_window demand=13630
  hit_rate no=0.3570, window=0.3895, token=0.7681, oracle=0.4010
  wasted ratio window=0.6105, token=0.2485, cost window=16669.20, token=6316.80
- th=0.4: no_warmup demand=14630, window demand=18744, token_pref demand=5277, oracle_window demand=18703
  hit_rate no=0.3570, window=0.1762, token=0.7681, oracle=0.1780
  wasted ratio window=0.5535, token=0.2485, cost window=19738.00, token=6316.80
- th=0.6: no_warmup demand=14630, window demand=14666, token_pref demand=5277, oracle_window demand=14666
  hit_rate no=0.3570, window=0.3555, token=0.7681, oracle=0.3555
  wasted ratio window=0.0000, token=0.2485, cost window=14666.00, token=6316.80

## Bucket Analysis
- th=0.0 bucket=low: n=68, avg_real_top2_share=0.3747, avg_real_entropy=2.8795, warmup_hit_rate=0.3895, wasted_ratio=0.6105, demand_load_reduction=0.3297
- th=0.0 bucket=medium: n=52, avg_real_top2_share=0.4598, avg_real_entropy=2.7679, warmup_hit_rate=0.3895, wasted_ratio=0.6105, demand_load_reduction=0.3297
- th=0.0 bucket=high: n=2, avg_real_top2_share=0.5991, avg_real_entropy=2.5690, warmup_hit_rate=0.3895, wasted_ratio=0.6105, demand_load_reduction=0.3297
- th=0.4 bucket=low: n=0, avg_real_top2_share=0.0000, avg_real_entropy=0.0000, warmup_hit_rate=0.1762, wasted_ratio=0.5535, demand_load_reduction=0.0955
- th=0.4 bucket=medium: n=52, avg_real_top2_share=0.4598, avg_real_entropy=2.7679, warmup_hit_rate=0.1762, wasted_ratio=0.5535, demand_load_reduction=0.0955
- th=0.4 bucket=high: n=2, avg_real_top2_share=0.5991, avg_real_entropy=2.5690, warmup_hit_rate=0.1762, wasted_ratio=0.5535, demand_load_reduction=0.0955
- th=0.6 bucket=low: n=0, avg_real_top2_share=0.0000, avg_real_entropy=0.0000, warmup_hit_rate=0.0932, wasted_ratio=0.3007, demand_load_reduction=0.0044
- th=0.6 bucket=medium: n=0, avg_real_top2_share=0.0000, avg_real_entropy=0.0000, warmup_hit_rate=0.0932, wasted_ratio=0.3007, demand_load_reduction=0.0044
- th=0.6 bucket=high: n=2, avg_real_top2_share=0.5991, avg_real_entropy=2.5690, warmup_hit_rate=0.0932, wasted_ratio=0.3007, demand_load_reduction=0.0044

## Recommended reuse_score_threshold: 0.0 (avg window_warmup total_cost=16669.20)
- Conclusion: prefill window-level expert demand can be used as warmup/scheduling signal if thresholding is applied.
