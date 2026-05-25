# Decode Uncertainty-aware Prefetch Experiment Report (V2)

## 1. Motivation
Round-2 re-evaluates gap-aware top3 using complete per-event top3 logs from predictor output and real router probabilities.

## 2. Experimental Setup
- dataset: /root/autodl-tmp/decode_predictor_dataset_history_window.pt
- checkpoint: /root/autodl-tmp/decode_predictor_history_weighted_bce_15.pt
- cache_capacity: 16
- device for predictor inference: cuda
- simulation: CPU Python LRU logic
- demand: strict real top2 per event (same-token future-layer event only)

## 3. Gap Threshold Sweep
- threshold mode: value
- thresholds: [0.0, 0.01, 0.03, 0.05, 0.1]
- selected threshold for ablation: 0.01

## 4. Policy Ablation
- policies: fixed_top2_baseline / gap_top3_always / gap_top3_cache_aware / gap_top3_retention_only

## 5. Prefetch vs Retention
- evaluated in ablation table with equal cache_capacity=16.

## 6. Main Findings
- pred_top3 is from real predictor inference outputs (not proxy from real router scores).
- real_top3 is from router probabilities in dataset (`future_router_probs_next1/next2`).
- immediate and boundary top3 usefulness are explicitly measured per current event.

## 7. Recommendation
- best policy in this run: gap_top3_always (distance=1, gap=0.01, min_top2=0.0)
- apply score_top2 filter when top3 expansion increases evictions without demand-load gain.
