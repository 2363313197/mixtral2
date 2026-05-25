# Decode History Ablation Comparison

## distance=1
| model | distance | top1_exact_acc | top2_set_acc | top2_hit_rate | any_hit_rate | confidence_0.5_coverage | confidence_0.5_selected_top2_hit_rate | confidence_0.5_selected_any_hit_rate | confidence_0.7_coverage | confidence_0.7_selected_top2_hit_rate | confidence_0.7_selected_any_hit_rate | vs_no_history_top2_hit_rate_abs | vs_no_history_top2_hit_rate_pct | vs_no_history_any_hit_rate_abs | vs_no_history_any_hit_rate_pct | vs_no_history_conf_0.5_selected_top2_hit_rate_abs | vs_no_history_conf_0.5_selected_top2_hit_rate_pct | vs_no_history_conf_0.7_selected_top2_hit_rate_abs | vs_no_history_conf_0.7_selected_top2_hit_rate_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no_history | 1 | 0.595750 | 0.483231 | 0.702765 | 0.922299 | 0.987647 | 0.708509 | 0.928002 | 0.959005 | 0.719875 | 0.938132 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| prev_router_only | 1 | 0.594118 | 0.482207 | 0.705309 | 0.928411 | 0.986335 | 0.710587 | 0.933162 | 0.958429 | 0.720325 | 0.940933 | 0.002544 | 0.362022 | 0.006112 | 0.662734 | 0.002078 | 0.293305 | 0.000449 | 0.062421 |
| prev_top2_only | 1 | 0.590502 | 0.482943 | 0.705085 | 0.927227 | 0.987583 | 0.710256 | 0.932113 | 0.962334 | 0.719082 | 0.939310 | 0.002320 | 0.330146 | 0.004928 | 0.534351 | 0.001747 | 0.246595 | -0.000794 | -0.110254 |
| recent_usage_only | 1 | 0.597478 | 0.489471 | 0.707933 | 0.926395 | 0.988511 | 0.712827 | 0.931205 | 0.962046 | 0.723571 | 0.940756 | 0.005168 | 0.735428 | 0.004096 | 0.444136 | 0.004318 | 0.609410 | 0.003696 | 0.513435 |
| all_history | 1 | 0.602407 | 0.495168 | 0.711470 | 0.927771 | 0.989919 | 0.715918 | 0.932338 | 0.965918 | 0.725193 | 0.940331 | 0.008705 | 1.238616 | 0.005472 | 0.593338 | 0.007409 | 1.045778 | 0.005318 | 0.738710 |

## distance=2
| model | distance | top1_exact_acc | top2_set_acc | top2_hit_rate | any_hit_rate | confidence_0.5_coverage | confidence_0.5_selected_top2_hit_rate | confidence_0.5_selected_any_hit_rate | confidence_0.7_coverage | confidence_0.7_selected_top2_hit_rate | confidence_0.7_selected_any_hit_rate | vs_no_history_top2_hit_rate_abs | vs_no_history_top2_hit_rate_pct | vs_no_history_any_hit_rate_abs | vs_no_history_any_hit_rate_pct | vs_no_history_conf_0.5_selected_top2_hit_rate_abs | vs_no_history_conf_0.5_selected_top2_hit_rate_pct | vs_no_history_conf_0.7_selected_top2_hit_rate_abs | vs_no_history_conf_0.7_selected_top2_hit_rate_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no_history | 2 | 0.607176 | 0.500331 | 0.719031 | 0.937731 | 0.996462 | 0.720456 | 0.939070 | 0.979729 | 0.725943 | 0.943126 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| prev_router_only | 2 | 0.599041 | 0.495602 | 0.715741 | 0.935880 | 0.996495 | 0.716914 | 0.936782 | 0.979828 | 0.722325 | 0.940972 | -0.003290 | -0.457608 | -0.001852 | -0.197482 | -0.003542 | -0.491568 | -0.003617 | -0.498277 |
| prev_top2_only | 2 | 0.601190 | 0.500893 | 0.717626 | 0.934358 | 0.995503 | 0.719157 | 0.935690 | 0.977348 | 0.725478 | 0.940924 | -0.001405 | -0.195461 | -0.003373 | -0.359700 | -0.001299 | -0.180310 | -0.000465 | -0.064004 |
| recent_usage_only | 2 | 0.607044 | 0.504861 | 0.721015 | 0.937169 | 0.996429 | 0.722338 | 0.938305 | 0.979365 | 0.727985 | 0.942801 | 0.001984 | 0.275945 | -0.000562 | -0.059950 | 0.001882 | 0.261279 | 0.002042 | 0.281334 |
| all_history | 2 | 0.609755 | 0.514649 | 0.726769 | 0.938889 | 0.996660 | 0.728110 | 0.940177 | 0.982804 | 0.733042 | 0.944347 | 0.007738 | 1.076184 | 0.001157 | 0.123426 | 0.007654 | 1.062352 | 0.007099 | 0.977925 |

