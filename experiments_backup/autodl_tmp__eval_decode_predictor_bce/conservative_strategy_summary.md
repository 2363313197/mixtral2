# Conservative Decode Protected Set Summary

## Size 1~2 Best
- strategy=budgeted_topk_per_layer, param=K=2
- avg_protected_size=2.0000, protected_hit=1.0000, protected_cov=0.2568

## Highest Efficiency
- strategy=budgeted_topk_per_layer, param=K=1, protected_efficiency=0.1285

## Top1-only Check
- best top1_only: th=0.5, size=7.0763, cov=0.8966, hit=1.0000

## Margin vs Direct Top2 Threshold
- best top1_plus_margin_top2: margin=0.2, size=7.1362, cov=0.9044, eff=0.1267
- best top2_conf_threshold_baseline: th=0.7, size=7.8633, cov=0.9883, eff=0.1257

## Budgeted TopK Tradeoff
- K=1: size=1.0000, cov=0.1285, hit=0.9995, eff=0.1285
- K=2: size=2.0000, cov=0.2568, hit=1.0000, eff=0.1284
- K=3: size=3.0000, cov=0.3846, hit=1.0000, eff=0.1282
- K=4: size=4.0000, cov=0.5120, hit=1.0000, eff=0.1280

## Hybrid Conservative
- size=2.0000, prefetch_size=2.0000, cov=0.2568, prefetch_cov=0.2568, eff=0.1284

## Recommended Rule
- protected_set: use `budgeted_topk_per_layer` with `K=2`
- prefetch_candidate: same rule but cap per layer-step to <=2 experts (or use hybrid conservative prefetch gating).
