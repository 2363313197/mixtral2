# Confidence Prefetch Simulation Summary

## no_prefetch_lru vs predictor threshold=0.5
- cap=8: demand_loads 22754 -> 5601, cache_hit_rate 0.4918 -> 0.8749, p99_cost 2.0000 -> 2.4000
- cap=16: demand_loads 22754 -> 5601, cache_hit_rate 0.4918 -> 0.8749, p99_cost 2.0000 -> 2.4000
- cap=32: demand_loads 22754 -> 5601, cache_hit_rate 0.4918 -> 0.8749, p99_cost 2.0000 -> 2.4000
- cap=64: demand_loads 14630 -> 5531, cache_hit_rate 0.6732 -> 0.8765, p99_cost 2.0000 -> 2.4000

## threshold=0.0 wasted prefetch impact
- cap=8: wasted_prefetches 7233 (thr0.0) vs 6895 (thr0.5), wasted_ratio 0.2946 vs 0.2867
- cap=16: wasted_prefetches 7233 (thr0.0) vs 6895 (thr0.5), wasted_ratio 0.2946 vs 0.2867
- cap=32: wasted_prefetches 7233 (thr0.0) vs 6895 (thr0.5), wasted_ratio 0.2946 vs 0.2867
- cap=64: wasted_prefetches 7165 (thr0.0) vs 6826 (thr0.5), wasted_ratio 0.3138 vs 0.3059

## threshold=0.7 coverage tradeoff vs 0.5
- cap=8: demand_loads 6113 (thr0.7) vs 5601 (thr0.5), useful_prefetches 16641 vs 17153
- cap=16: demand_loads 6113 (thr0.7) vs 5601 (thr0.5), useful_prefetches 16641 vs 17153
- cap=32: demand_loads 6113 (thr0.7) vs 5601 (thr0.5), useful_prefetches 16641 vs 17153
- cap=64: demand_loads 6041 (thr0.7) vs 5531 (thr0.5), useful_prefetches 14833 vs 15492

## exclude_final_layer strategy impact
- cap=8: wasted_prefetches 6895 -> 6445, evictions 29641 -> 29191, cost 6980.00 -> 7023.00
- cap=16: wasted_prefetches 6895 -> 6445, evictions 29633 -> 29183, cost 6980.00 -> 7023.00
- cap=32: wasted_prefetches 6895 -> 6445, evictions 29617 -> 29167, cost 6980.00 -> 7023.00
- cap=64: wasted_prefetches 6826 -> 6416, evictions 27785 -> 27162, cost 6896.20 -> 6905.20

## oracle gap
- cap=8: oracle demand_loads=0 vs predictor0.5=5601, oracle cache_hit_rate=1.0000 vs predictor0.5=0.8749
- cap=16: oracle demand_loads=0 vs predictor0.5=5601, oracle cache_hit_rate=1.0000 vs predictor0.5=0.8749
- cap=32: oracle demand_loads=0 vs predictor0.5=5601, oracle cache_hit_rate=1.0000 vs predictor0.5=0.8749
- cap=64: oracle demand_loads=0 vs predictor0.5=5531, oracle cache_hit_rate=1.0000 vs predictor0.5=0.8765
