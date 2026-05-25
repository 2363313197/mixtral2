# Decode Protected Cache Prompt-aware Summary

- input_rows=61488, unique_events=31248, unique_prompts=16, real_mismatch_warnings=0

## cache_scope=per_prompt
- cap=8: baseline hit=0.0000, demand=62496; k1/k2/k3 demand=62496/62496/62496
  prefetch1/2 demand=37055/19190, p95=2.20/2.20, p99=2.20/2.40
  useful_prefetch d1/d2 (pref2)=21600/21706, oracle demand=62496
- cap=16: baseline hit=0.0000, demand=62496; k1/k2/k3 demand=62496/62496/62496
  prefetch1/2 demand=37055/19190, p95=2.20/2.20, p99=2.20/2.40
  useful_prefetch d1/d2 (pref2)=21600/21706, oracle demand=62496
- cap=32: baseline hit=0.0000, demand=62496; k1/k2/k3 demand=62496/62496/62496
  prefetch1/2 demand=37055/19190, p95=2.20/2.20, p99=2.20/2.40
  useful_prefetch d1/d2 (pref2)=21600/21706, oracle demand=62496
- cap=64: baseline hit=0.3428, demand=41070; k1/k2/k3 demand=41070/41070/41070
  prefetch1/2 demand=34351/19189, p95=2.20/2.20, p99=2.20/2.40
  useful_prefetch d1/d2 (pref2)=21563/21674, oracle demand=41070

## cache_scope=global
- cap=8: baseline hit=0.0000, demand=62496; k1/k2/k3 demand=62496/62496/62496
  prefetch1/2 demand=37055/19190, p95=2.20/2.20, p99=2.20/2.40
  useful_prefetch d1/d2 (pref2)=21600/21706, oracle demand=62496
- cap=16: baseline hit=0.0000, demand=62496; k1/k2/k3 demand=62496/62496/62496
  prefetch1/2 demand=37055/19190, p95=2.20/2.20, p99=2.20/2.40
  useful_prefetch d1/d2 (pref2)=21600/21706, oracle demand=62496
- cap=32: baseline hit=0.0000, demand=62496; k1/k2/k3 demand=62496/62496/62496
  prefetch1/2 demand=37055/19190, p95=2.20/2.20, p99=2.20/2.40
  useful_prefetch d1/d2 (pref2)=21600/21706, oracle demand=62496
- cap=64: baseline hit=0.3461, demand=40866; k1/k2/k3 demand=40866/40866/40866
  prefetch1/2 demand=34320/19189, p95=2.20/2.20, p99=2.20/2.40
  useful_prefetch d1/d2 (pref2)=21563/21674, oracle demand=40866

## Recommended Default
- strategy=protected_k2_prefetch2, scope=per_prompt, cap=64, prefetch_budget=2
- total_cost=22981.60, hit_rate=0.6930, demand_loads=19189
