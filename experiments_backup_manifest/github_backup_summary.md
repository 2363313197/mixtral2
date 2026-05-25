# GitHub Backup Summary

1. 本轮没有删除任何文件。
2. 本轮没有 tar/zip/gzip 打包。
3. GitHub 目标仓库：https://github.com/2363313197/mixtral2
4. experiments_backup 总大小：21M
5. 复制到 Git 的实验结果目录：
- autodl_tmp__bce_predictor_error_analysis
- autodl_tmp__confidence_prefetch_sim
- autodl_tmp__confidence_prefetch_sim_v2
- autodl_tmp__decode_accuracy_enhancement_compare.csv
- autodl_tmp__decode_accuracy_enhancement_compare.json
- autodl_tmp__decode_accuracy_enhancement_compare.md
- autodl_tmp__decode_prediction_error_analysis
- autodl_tmp__decode_protected_cache_sim
- autodl_tmp__decode_protected_cache_sim_promptaware
- autodl_tmp__decode_reuse_analysis
- autodl_tmp__decode_uncertainty_prefetch_experiments
- autodl_tmp__decode_uncertainty_prefetch_experiments_v2
- autodl_tmp__eval_bce_with_future_router_probs
- autodl_tmp__eval_confidence_top2
- autodl_tmp__eval_decode_ablation_prev_router_only
- autodl_tmp__eval_decode_ablation_prev_top2_only
- autodl_tmp__eval_decode_ablation_recent_usage_only
- autodl_tmp__eval_decode_baseline_no_history
- autodl_tmp__eval_decode_history
- autodl_tmp__eval_decode_history_ablation
- autodl_tmp__eval_decode_history_v2
- autodl_tmp__eval_decode_history_window_w4
- autodl_tmp__eval_decode_predictor_bce
- autodl_tmp__eval_decode_weighted_bce_13
- autodl_tmp__eval_decode_weighted_bce_15
- autodl_tmp__eval_layer_aware_best
- autodl_tmp__eval_loss_ablation_bce
- autodl_tmp__eval_loss_ablation_bce_top1ce
- autodl_tmp__eval_loss_ablation_bce_top1ce_top2ce
- autodl_tmp__eval_loss_ablation_bce_top1ce_top2ce_kl
- autodl_tmp__eval_loss_ablation_bce_top1ce_top2ce_kl_ranking
- autodl_tmp__eval_random_layer_aware_compare
- autodl_tmp__layer_aware_predictor_compare.json
- autodl_tmp__loss_ablation_compare.json
- autodl_tmp__loss_ablation_compare.md
- autodl_tmp__prefill_dataset_check
- autodl_tmp__prefill_predictor_breakdown
- autodl_tmp__prefill_predictor_debug
- autodl_tmp__prefill_predictor_eval_compare.json
- autodl_tmp__prefill_predictor_eval_compare_independent.json
- autodl_tmp__prefill_predictor_eval_random
- autodl_tmp__prefill_predictor_eval_random_independent
- autodl_tmp__prefill_predictor_eval_trained
- autodl_tmp__prefill_predictor_eval_trained_independent
- autodl_tmp__prefill_window_expert_demand
- autodl_tmp__prefill_window_warmup_sim
- autodl_tmp__prompts_decode_40.txt
- autodl_tmp__router_prob_vs_top2_missing
- mixtral_offloading__README.md
- mixtral_offloading__notebooks
- mixtral_offloading__requirements.txt
- mixtral_offloading__scripts
- mixtral_offloading__src

6. 没有复制的大文件清单：
- experiments_backup_manifest/large_files_not_copied.md
- experiments_backup_manifest/large_files_manual_check.md

7. git commit hash：451c6cd8b122a5e5ac8817b586b1c1935cc69e9a 
8. git push 是否成功：否（需要交互式 GitHub 凭据）
9. 手动 push 命令：
```bash
cd /root/mixtral-offloading
git push -u origin main
```
如果远程有提交冲突（禁止 force）：
```bash
cd /root/mixtral-offloading
git pull --rebase origin main
git push -u origin main
```

10. 下一步可以考虑删除哪些文件：
- 先人工审核 experiments_backup_manifest/large_files_manual_check.md 中标记为 `can_delete_after_confirm` 或 `unknown_manual_check` 的大文件。

11. 哪些目录绝对不要删：
- /root/autodl-tmp/models
- /root/autodl-tmp/*checkpoint*（如仍需复现实验）
- /root/.cache/huggingface（仅在确认可重下后再处理）
