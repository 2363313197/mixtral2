| model | distance | top1_exact_acc | top2_set_acc | top2_hit_rate | any_hit_rate | num_tokens | confidence_0.5_coverage | confidence_0.5_selected_top2_hit_rate | confidence_0.5_selected_any_hit_rate | confidence_0.7_coverage | confidence_0.7_selected_top2_hit_rate | confidence_0.7_selected_any_hit_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Group A BCE only | 1 | 0.571855 | 0.591720 | 0.760965 | 0.930210 | 11377 | 0.977674 | 0.771060 | 0.938236 | 0.919399 | 0.795459 | 0.956119 |
| Group A BCE only | 2 | 0.591553 | 0.606085 | 0.773660 | 0.941235 | 11010 | 0.990463 | 0.777625 | 0.943879 | 0.941417 | 0.795803 | 0.955813 |
| Group B BCE+top1CE | 1 | 0.487651 | 0.498550 | 0.691439 | 0.884328 | 11377 | 0.258592 | 0.940517 | 0.993202 | 0.000967 | 0.909091 | 1.000000 |
| Group B BCE+top1CE | 2 | 0.494823 | 0.507539 | 0.702180 | 0.896821 | 11010 | 0.250863 | 0.947683 | 0.992397 | 0.002361 | 0.961538 | 1.000000 |
| Group C BCE+top1CE+top2CE | 1 | 0.467434 | 0.445724 | 0.656544 | 0.867364 | 11377 | 0.011427 | 0.969231 | 1.000000 | 0.000000 | 0.000000 | 0.000000 |
| Group C BCE+top1CE+top2CE | 2 | 0.508265 | 0.455495 | 0.669664 | 0.883833 | 11010 | 0.016712 | 0.948370 | 0.989130 | 0.000000 | 0.000000 | 0.000000 |
| Group D BCE+top1CE+top2CE+KL | 1 | 0.616419 | 0.517272 | 0.707744 | 0.898216 | 11377 | 0.171047 | 0.883350 | 0.990750 | 0.003692 | 0.892857 | 1.000000 |
| Group D BCE+top1CE+top2CE+KL | 2 | 0.635332 | 0.537693 | 0.726975 | 0.916258 | 11010 | 0.176113 | 0.886024 | 0.988654 | 0.004723 | 0.923077 | 1.000000 |
| Group E BCE+top1CE+top2CE+KL+ranking | 1 | 0.604201 | 0.515426 | 0.706337 | 0.897249 | 11377 | 0.146436 | 0.872149 | 0.991597 | 0.002988 | 0.882353 | 1.000000 |
| Group E BCE+top1CE+top2CE+KL+ranking | 2 | 0.632607 | 0.530427 | 0.720254 | 0.910082 | 11010 | 0.172480 | 0.866245 | 0.986309 | 0.003633 | 0.900000 | 1.000000 |

## Improvement vs Group A BCE only
### Group B BCE+top1CE
- distance=1
  - top1_exact_acc abs/pct: -0.084205 / -14.72%
  - top2_hit_rate abs/pct: -0.069526 / -9.14%
  - any_hit_rate abs/pct: -0.045882 / -4.93%
  - confidence_0.5_selected_top2_hit_rate abs/pct: 0.169457 / 21.98%
- distance=2
  - top1_exact_acc abs/pct: -0.096730 / -16.35%
  - top2_hit_rate abs/pct: -0.071480 / -9.24%
  - any_hit_rate abs/pct: -0.044414 / -4.72%
  - confidence_0.5_selected_top2_hit_rate abs/pct: 0.170058 / 21.87%
### Group C BCE+top1CE+top2CE
- distance=1
  - top1_exact_acc abs/pct: -0.104421 / -18.26%
  - top2_hit_rate abs/pct: -0.104421 / -13.72%
  - any_hit_rate abs/pct: -0.062846 / -6.76%
  - confidence_0.5_selected_top2_hit_rate abs/pct: 0.198171 / 25.70%
- distance=2
  - top1_exact_acc abs/pct: -0.083288 / -14.08%
  - top2_hit_rate abs/pct: -0.103996 / -13.44%
  - any_hit_rate abs/pct: -0.057402 / -6.10%
  - confidence_0.5_selected_top2_hit_rate abs/pct: 0.170745 / 21.96%
### Group D BCE+top1CE+top2CE+KL
- distance=1
  - top1_exact_acc abs/pct: 0.044564 / 7.79%
  - top2_hit_rate abs/pct: -0.053221 / -6.99%
  - any_hit_rate abs/pct: -0.031994 / -3.44%
  - confidence_0.5_selected_top2_hit_rate abs/pct: 0.112290 / 14.56%
- distance=2
  - top1_exact_acc abs/pct: 0.043778 / 7.40%
  - top2_hit_rate abs/pct: -0.046685 / -6.03%
  - any_hit_rate abs/pct: -0.024977 / -2.65%
  - confidence_0.5_selected_top2_hit_rate abs/pct: 0.108399 / 13.94%
### Group E BCE+top1CE+top2CE+KL+ranking
- distance=1
  - top1_exact_acc abs/pct: 0.032346 / 5.66%
  - top2_hit_rate abs/pct: -0.054628 / -7.18%
  - any_hit_rate abs/pct: -0.032961 / -3.54%
  - confidence_0.5_selected_top2_hit_rate abs/pct: 0.101089 / 13.11%
- distance=2
  - top1_exact_acc abs/pct: 0.041054 / 6.94%
  - top2_hit_rate abs/pct: -0.053406 / -6.90%
  - any_hit_rate abs/pct: -0.031153 / -3.31%
  - confidence_0.5_selected_top2_hit_rate abs/pct: 0.088620 / 11.40%
