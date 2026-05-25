# Prefetch Simulator V2 Summary

## 1) bandwidth_waste_cost=0.0 best threshold
- cap=8: best=oracle_prefetch, total_cost=0.00, demand_loads=0, late_prefetch_misses=0
- cap=16: best=oracle_prefetch, total_cost=0.00, demand_loads=0, late_prefetch_misses=0
- cap=32: best=oracle_prefetch, total_cost=0.00, demand_loads=0, late_prefetch_misses=0
- cap=64: best=oracle_prefetch, total_cost=0.00, demand_loads=0, late_prefetch_misses=0

## 2) bandwidth_waste_cost=0.5 / 1.0 best threshold
### waste_cost=0.5
- cap=8: best=oracle_prefetch, total_cost=0.00, wasted_prefetches=0
- cap=16: best=oracle_prefetch, total_cost=0.00, wasted_prefetches=0
- cap=32: best=oracle_prefetch, total_cost=0.00, wasted_prefetches=0
- cap=64: best=oracle_prefetch, total_cost=0.00, wasted_prefetches=0
### waste_cost=1.0
- cap=8: best=oracle_prefetch, total_cost=0.00, wasted_prefetches=0
- cap=16: best=oracle_prefetch, total_cost=0.00, wasted_prefetches=0
- cap=32: best=oracle_prefetch, total_cost=0.00, wasted_prefetches=0
- cap=64: best=oracle_prefetch, total_cost=0.00, wasted_prefetches=0

## 3) confidence filtering value under high bandwidth pressure
- waste_cost=0.5: avg_total_cost thr0.0=20709.38, thr0.5=20604.81, thr0.7=20051.50; avg_wasted_prefetches thr0.0=7385.1, thr0.5=7359.1, thr0.7=7141.4
- waste_cost=1.0: avg_total_cost thr0.0=24401.94, thr0.5=24284.38, thr0.7=23622.19; avg_wasted_prefetches thr0.0=7385.1, thr0.5=7359.1, thr0.7=7141.4

## 4) threshold=0.5 balance
- waste_cost=0.5: demand_loads thr0.0=12292.0, thr0.5=12257.5, thr0.7=12122.1; wasted_prefetches thr0.0=7385.1, thr0.5=7359.1, thr0.7=7141.4.

## 5) transfer_latency 1 vs 2
- latency=1: avg_late_prefetch_misses=9335.5, avg_demand_loads=12257.5, avg_hit_rate=0.4613
- latency=2: avg_late_prefetch_misses=9335.5, avg_demand_loads=12257.5, avg_hit_rate=0.4613

## 6) predictor vs oracle gap
- waste_cost=0.0: oracle demand_loads=10827.6 vs predictor0.5=12257.5; oracle late_misses=10785.4 vs predictor0.5=9335.5; oracle hit_rate=0.5241 vs predictor0.5=0.4613.
- waste_cost=0.5: oracle demand_loads=10827.6 vs predictor0.5=12257.5; oracle late_misses=10785.4 vs predictor0.5=9335.5; oracle hit_rate=0.5241 vs predictor0.5=0.4613.

## 7) exclude_final_layer policy
- waste_cost=0.0: exclude_final p99=3.0000 vs thr0.5=3.0000, wasted=7341.4 vs 7359.1, demand_loads=12414.6 vs 12257.5
- waste_cost=0.5: exclude_final p99=4.0000 vs thr0.5=4.0000, wasted=7341.4 vs 7359.1, demand_loads=12414.6 vs 12257.5
- waste_cost=1.0: exclude_final p99=5.0000 vs thr0.5=5.0000, wasted=7341.4 vs 7359.1, demand_loads=12414.6 vs 12257.5
