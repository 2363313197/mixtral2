# Decode Accuracy Enhancement Compare

## distance=1
| model | distance | top1_exact_acc | top2_set_acc | top2_hit_rate | any_hit_rate | real_top1_covered_by_pred_top2_rate | real_top2_covered_by_pred_top2_rate | both_covered_rate | selected_top2_hit_rate@0.5 | selected_top2_hit_rate@0.7 |
|---|---|---|---|---|---|---|---|---|---|---|
| no_history | 1 | 0.595750 | 0.483231 | 0.702765 | 0.922299 | 0.810900 | 0.594630 | 0.483231 | 0.708509 | 0.719875 |
| all_history | 1 | 0.594406 | 0.476510 | 0.699693 | 0.922875 | 0.810964 | 0.588422 | 0.476510 | 0.704038 | 0.713985 |
| weighted_bce_13 | 1 | 0.583397 | 0.480447 | 0.699709 | 0.918971 | 0.809172 | 0.590246 | 0.480447 | 0.708493 | 0.720766 |
| weighted_bce_15 | 1 | 0.577349 | 0.470686 | 0.693628 | 0.916571 | 0.799187 | 0.588070 | 0.470686 | 0.703129 | 0.715726 |
| history_window_w4 | 1 | 0.601382 | 0.480735 | 0.700397 | 0.920059 | 0.812884 | 0.587910 | 0.480735 | 0.705863 | 0.716586 |

## distance=2
| model | distance | top1_exact_acc | top2_set_acc | top2_hit_rate | any_hit_rate | real_top1_covered_by_pred_top2_rate | real_top2_covered_by_pred_top2_rate | both_covered_rate | selected_top2_hit_rate@0.5 | selected_top2_hit_rate@0.7 |
|---|---|---|---|---|---|---|---|---|---|---|
| no_history | 2 | 0.607176 | 0.500331 | 0.719031 | 0.937731 | 0.827282 | 0.610780 | 0.500331 | 0.720456 | 0.725943 |
| all_history | 2 | 0.601918 | 0.496032 | 0.715179 | 0.934325 | 0.825132 | 0.605225 | 0.496032 | 0.716339 | 0.721208 |
| weighted_bce_13 | 2 | 0.595701 | 0.492493 | 0.712384 | 0.932275 | 0.822222 | 0.602546 | 0.492493 | 0.715724 | 0.724055 |
| weighted_bce_15 | 2 | 0.582308 | 0.484623 | 0.706895 | 0.929167 | 0.813690 | 0.600099 | 0.484623 | 0.710584 | 0.718959 |
| history_window_w4 | 2 | 0.603009 | 0.497520 | 0.715046 | 0.932573 | 0.826124 | 0.603968 | 0.497520 | 0.716575 | 0.722470 |

