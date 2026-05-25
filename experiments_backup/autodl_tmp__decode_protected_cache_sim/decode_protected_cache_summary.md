# Decode Protected Cache Summary

## cache_capacity=8
- demand_loads baseline=15253 k1=15253 k2=15253 k3=15253
- hit_rate baseline=0.0000 k1=0.0000 k2=0.0000 k3=0.0000
- prefetch demand_loads k2_prefetch1=13301 k2_prefetch2=11351
- prefetch wasted_ratio k2_prefetch1=0.0005 k2_prefetch2=0.0010
- p95/p99 baseline=8.0000/8.0000 k2=8.0000/8.0000
- oracle gap demand_loads oracle=15253 vs k2=15253
## cache_capacity=16
- demand_loads baseline=15253 k1=15253 k2=15253 k3=15253
- hit_rate baseline=0.0000 k1=0.0000 k2=0.0000 k3=0.0000
- prefetch demand_loads k2_prefetch1=13301 k2_prefetch2=11351
- prefetch wasted_ratio k2_prefetch1=0.0005 k2_prefetch2=0.0010
- p95/p99 baseline=8.0000/8.0000 k2=8.0000/8.0000
- oracle gap demand_loads oracle=15253 vs k2=15253
## cache_capacity=32
- demand_loads baseline=15253 k1=15253 k2=15253 k3=15253
- hit_rate baseline=0.0000 k1=0.0000 k2=0.0000 k3=0.0000
- prefetch demand_loads k2_prefetch1=13301 k2_prefetch2=11351
- prefetch wasted_ratio k2_prefetch1=0.0005 k2_prefetch2=0.0010
- p95/p99 baseline=8.0000/8.0000 k2=8.0000/8.0000
- oracle gap demand_loads oracle=15253 vs k2=15253
## cache_capacity=64
- demand_loads baseline=15253 k1=15253 k2=15253 k3=15253
- hit_rate baseline=0.0000 k1=0.0000 k2=0.0000 k3=0.0000
- prefetch demand_loads k2_prefetch1=13301 k2_prefetch2=11351
- prefetch wasted_ratio k2_prefetch1=0.0005 k2_prefetch2=0.0010
- p95/p99 baseline=8.0000/8.0000 k2=8.0000/8.0000
- oracle gap demand_loads oracle=15253 vs k2=15253

## Early/Mid/Late Decode Hit Rate (aggregate)
- early: baseline=0.0000, protected_k2=0.0000
- mid: baseline=0.0000, protected_k2=0.0000
- late: baseline=0.0000, protected_k2=0.0000

## Recommended Default
- strategy=protected_k2_prefetch2, cache_capacity=8, prefetch_budget=2
- estimated_total_cost=11351.80, hit_rate=0.2558, demand_loads=11351
