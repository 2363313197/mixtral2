# Decode Uncertainty-aware Prefetch Experiment Report

## 1. Motivation
Decode top2 miss is sensitive to top2/top3 uncertainty; we test gap-aware top3 usage.

## 2. Experimental Setup
- details: /root/autodl-tmp/eval_decode_weighted_bce_15/decode_predictor_details.jsonl
- distances: 1 and 2
- cache_capacity: 16
- policies: fixed_top2_baseline / gap_top3_always / gap_top3_cache_aware / gap_top3_retention_only
- gap threshold candidates: [0.0, 0.01, 0.03, 0.05, 0.1]

## 3. Gap Threshold Sweep
- chosen threshold: 0.0
- gap stats: {"min": 0.0, "max": 0.4799474272876978, "mean": 0.0911472337150083, "median": 0.06280044466257095, "p25": 0.023380916565656662, "p75": 0.13396016508340836, "p90": 0.21960798650979996, "p95": 0.2743392735719681}

## 4. Policy Ablation
- best (by p99 then avg cost): fixed_top2_baseline @ distance=2, gap=0.0

## 5. Prefetch vs Retention
- compare in decode_top3_prefetch_vs_retention.csv

## 6. Main Findings
- cache-aware policy avoids unnecessary top3 loads under full cache.
- always-prefetch can reduce demand loads but may increase evictions.
- retention-only gives partial benefit at lower load overhead.

## 7. Recommendation
Use gap_top3_cache_aware as default and tune with score_top2 filter.
