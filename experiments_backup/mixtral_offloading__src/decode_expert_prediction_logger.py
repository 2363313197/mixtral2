from __future__ import annotations

import json
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import DefaultDict, Dict, List, Tuple

import torch


@dataclass
class _PendingDecodePrediction:
    source_layer_idx: int
    target_layer_idx: int
    distance: int
    decode_step_idx: int
    token_idx: int
    pred_top2: torch.Tensor
    pred_top3: torch.Tensor
    pred_score_top3: torch.Tensor
    confidence_top1: torch.Tensor
    confidence_top2: torch.Tensor
    confidence_sum_top2: torch.Tensor
    confidence_margin_2_3: torch.Tensor
    real_router_probs: torch.Tensor = None


class DecodeExpertPredictionLogger:
    def __init__(self, num_layers: int, save_details: bool = False, confidence_thresholds: List[float] = None):
        self.num_layers = num_layers
        self.save_details = save_details
        self.current_prompt_id = "unknown"
        self.confidence_thresholds = confidence_thresholds or [0.0, 0.5, 0.7]
        self._decode_step_idx = -1

        self._pending_by_target: DefaultDict[int, List[_PendingDecodePrediction]] = defaultdict(list)
        self._overall = {
            1: {"top1_exact": 0.0, "top2_set": 0.0, "top2_hit": 0.0, "any_hit": 0.0, "num_tokens": 0},
            2: {"top1_exact": 0.0, "top2_set": 0.0, "top2_hit": 0.0, "any_hit": 0.0, "num_tokens": 0},
        }
        self._selected = {
            1: {str(t): {"top2_hit": 0.0, "any_hit": 0.0, "num_tokens": 0} for t in self.confidence_thresholds},
            2: {str(t): {"top2_hit": 0.0, "any_hit": 0.0, "num_tokens": 0} for t in self.confidence_thresholds},
        }
        self._details: List[Dict] = []

        # prompt-scoped decode history used for history-aware predictor inference
        self._history_by_prompt_layer: DefaultDict[Tuple[str, int], deque] = defaultdict(deque)

    def start_prompt(self, prompt_id: str) -> None:
        self.current_prompt_id = prompt_id
        self._decode_step_idx = -1
        self._pending_by_target.clear()
        keys_to_drop = [k for k in self._history_by_prompt_layer.keys() if k[0] == prompt_id]
        for k in keys_to_drop:
            del self._history_by_prompt_layer[k]

    def on_new_decode_step(self) -> None:
        self._decode_step_idx += 1

    def _build_history_features(self, source_layer_idx: int, device: torch.device, dtype: torch.dtype, num_experts: int):
        hist_key = (self.current_prompt_id, int(source_layer_idx))
        hist = self._history_by_prompt_layer.get(hist_key, deque())

        prev_rp = torch.zeros((1, num_experts), dtype=dtype, device=device)
        prev_t2 = torch.zeros((1, num_experts), dtype=dtype, device=device)
        rw4 = torch.zeros((1, num_experts), dtype=dtype, device=device)
        rw8 = torch.zeros((1, num_experts), dtype=dtype, device=device)
        rpw4 = torch.zeros((1, 4, num_experts), dtype=dtype, device=device)
        t2w4 = torch.zeros((1, 4, num_experts), dtype=dtype, device=device)

        if len(hist) > 0:
            prev_rp[0] = hist[-1]["router_probs"].to(device=device, dtype=dtype)
            prev_t2[0] = hist[-1]["top2_multihot"].to(device=device, dtype=dtype)

            hlist = list(hist)
            used_w4 = hlist[-4:]
            offset = 4 - len(used_w4)
            for i, row in enumerate(used_w4):
                rpw4[0, offset + i] = row['router_probs'].to(device=device, dtype=dtype)
                t2w4[0, offset + i] = row['top2_multihot'].to(device=device, dtype=dtype)
            for win, out in [(4, rw4), (8, rw8)]:
                used = hlist[-win:]
                if used:
                    acc = torch.zeros((num_experts,), dtype=torch.float32, device=device)
                    for row in used:
                        acc += row["top2_multihot"].to(device=device, dtype=torch.float32)
                    acc /= float(len(used))
                    out[0] = acc.to(dtype=dtype)
        return prev_rp, prev_t2, rw4, rw8, rpw4, t2w4

    @torch.inference_mode()
    def record_predictions(self, source_layer_idx: int, hidden_states: torch.Tensor, current_router_probs: torch.Tensor, predictor) -> None:
        # decode only seq_len==1
        if hidden_states.dim() == 3:
            n = hidden_states.size(0) * hidden_states.size(1)
        else:
            n = hidden_states.size(0)
        source_layers = torch.full((n,), source_layer_idx, dtype=torch.long, device=hidden_states.device)

        prev_rp = prev_t2 = rw4 = rw8 = rpw4 = t2w4 = None
        if getattr(predictor, "use_decode_history", False):
            num_experts = int(current_router_probs.size(-1))
            prev_rp, prev_t2, rw4, rw8, rpw4, t2w4 = self._build_history_features(
                source_layer_idx=source_layer_idx,
                device=hidden_states.device,
                dtype=current_router_probs.dtype,
                num_experts=num_experts,
            )

        pred = predictor.predict_top2(
            hidden_states=hidden_states,
            source_layers=source_layers,
            current_router_probs=current_router_probs,
            prev_same_layer_router_probs=prev_rp,
            prev_same_layer_top2_multihot=prev_t2,
            recent_same_layer_expert_usage_w4=rw4,
            recent_same_layer_expert_usage_w8=rw8,
            prev_same_layer_router_probs_w4=rpw4,
            prev_same_layer_top2_multihot_w4=t2w4,
        )

        for dist, target, top2_key, conf_key in [
            (1, source_layer_idx + 1, "pred_top2_next1", "confidence_next1"),
            (2, source_layer_idx + 2, "pred_top2_next2", "confidence_next2"),
        ]:
            if target >= self.num_layers:
                continue
            conf = pred[conf_key]
            self._pending_by_target[target].append(
                _PendingDecodePrediction(
                    source_layer_idx=source_layer_idx,
                    target_layer_idx=target,
                    distance=dist,
                    decode_step_idx=max(0, self._decode_step_idx),
                    token_idx=max(0, self._decode_step_idx),
                    pred_top2=pred[top2_key].detach().cpu(),
                    pred_top3=pred["pred_top3_next1"].detach().cpu() if dist == 1 else pred["pred_top3_next2"].detach().cpu(),
                    pred_score_top3=pred["pred_top3_prob_next1"].detach().cpu() if dist == 1 else pred["pred_top3_prob_next2"].detach().cpu(),
                    confidence_top1=conf["confidence_top1"].detach().cpu(),
                    confidence_top2=conf["confidence_top2"].detach().cpu(),
                    confidence_sum_top2=conf["confidence_sum_top2"].detach().cpu(),
                    confidence_margin_2_3=conf["confidence_margin_2_3"].detach().cpu(),
                )
            )

    @torch.inference_mode()
    def consume_real_top2(self, target_layer_idx: int, real_top2: torch.Tensor, target_router_probs: torch.Tensor = None) -> None:
        pending = self._pending_by_target.pop(target_layer_idx, [])
        real_cpu = real_top2.detach().cpu()

        if real_cpu.size(0) > 0:
            labels = real_cpu[0, :2].to(dtype=torch.long)
            num_experts = int(real_cpu.max().item() + 1) if real_cpu.numel() > 0 else 8
            num_experts = max(8, num_experts)
            top2_multihot = torch.zeros((num_experts,), dtype=torch.float32)
            top2_multihot.scatter_(0, labels, 1.0)
            hist_key = (self.current_prompt_id, int(target_layer_idx))
            hist = self._history_by_prompt_layer[hist_key]
            hist.append({"router_probs": (target_router_probs.detach().cpu()[0].to(dtype=torch.float32) if target_router_probs is not None and target_router_probs.size(0) > 0 else torch.zeros((num_experts,), dtype=torch.float32)), "top2_multihot": top2_multihot})
            if len(hist) > 8:
                hist.popleft()

        if not pending:
            return

        for entry in pending:
            n = min(entry.pred_top2.size(0), real_cpu.size(0))
            if n <= 0:
                continue
            pred = entry.pred_top2[:n]
            real = real_cpu[:n]
            cs = entry.confidence_sum_top2[:n]

            top1_exact = (pred[:, 0] == real[:, 0]).float()
            top2_set = (torch.sort(pred, dim=-1).values == torch.sort(real, dim=-1).values).all(dim=-1).float()
            hits = (pred.unsqueeze(2) == real.unsqueeze(1)).any(dim=2).float()
            top2_hit = hits.sum(dim=1) / 2.0
            any_hit = (hits.sum(dim=1) > 0).float()

            d = entry.distance
            self._overall[d]["top1_exact"] += float(top1_exact.sum().item())
            self._overall[d]["top2_set"] += float(top2_set.sum().item())
            self._overall[d]["top2_hit"] += float(top2_hit.sum().item())
            self._overall[d]["any_hit"] += float(any_hit.sum().item())
            self._overall[d]["num_tokens"] += int(n)

            for t in self.confidence_thresholds:
                mask = cs >= float(t)
                k = str(t)
                cnt = int(mask.sum().item())
                if cnt == 0:
                    continue
                self._selected[d][k]["top2_hit"] += float(top2_hit[mask].sum().item())
                self._selected[d][k]["any_hit"] += float(any_hit[mask].sum().item())
                self._selected[d][k]["num_tokens"] += cnt

            real_probs = target_router_probs.detach().cpu()[:n].to(torch.float32) if target_router_probs is not None else None
            if self.save_details:
                for i in range(n):
                    rr = real_probs[i] if real_probs is not None else None
                    if rr is not None:
                        top3 = torch.topk(rr, k=min(3, rr.numel()), dim=-1)
                        real_top1_prob = float(top3.values[0].item())
                        real_top2_prob = float(top3.values[1].item()) if top3.values.numel() > 1 else 0.0
                        real_top3_prob = float(top3.values[2].item()) if top3.values.numel() > 2 else 0.0
                        real_top2_top3_gap = real_top2_prob - real_top3_prob
                        real_router_probs_list = [float(x) for x in rr.tolist()]
                    else:
                        real_top1_prob = 0.0
                        real_top2_prob = 0.0
                        real_top3_prob = 0.0
                        real_top2_top3_gap = 0.0
                        real_router_probs_list = []
                    pred_top3_idx = entry.pred_top3[i]
                    pred_top1 = int(pred_top3_idx[0].item())
                    pred_top2 = int(pred_top3_idx[1].item())
                    pred_top3 = int(pred_top3_idx[2].item())
                    pred_score_top1 = float(entry.pred_score_top3[i, 0].item())
                    pred_score_top2 = float(entry.pred_score_top3[i, 1].item())
                    pred_score_top3 = float(entry.pred_score_top3[i, 2].item())

                    real_top_sorted = torch.topk(rr, k=min(3, rr.numel()), dim=-1).indices if rr is not None else None
                    real_top1 = int(real_top_sorted[0].item()) if real_top_sorted is not None and real_top_sorted.numel() > 0 else int(real[i, 0])
                    real_top2_idx = int(real_top_sorted[1].item()) if real_top_sorted is not None and real_top_sorted.numel() > 1 else int(real[i, 1])
                    real_top3_idx = int(real_top_sorted[2].item()) if real_top_sorted is not None and real_top_sorted.numel() > 2 else -1

                    any_hit_top2 = int((pred_top1 in {real_top1, real_top2_idx}) or (pred_top2 in {real_top1, real_top2_idx}))
                    any_hit_top3 = int((pred_top1 in {real_top1, real_top2_idx}) or (pred_top2 in {real_top1, real_top2_idx}) or (pred_top3 in {real_top1, real_top2_idx}))

                    self._details.append(
                        {
                            "request_id": self.current_prompt_id,
                            "prompt_id": self.current_prompt_id,
                            "decode_step": entry.decode_step_idx,
                            "decode_step_idx": entry.decode_step_idx,
                            "token_idx": entry.token_idx,
                            "layer_id": entry.source_layer_idx,
                            "future_layer_id": entry.target_layer_idx,
                            "source_layer": entry.source_layer_idx,
                            "target_layer": entry.target_layer_idx,
                            "distance": d,
                            "pred_top1": pred_top1,
                            "pred_top2": pred_top2,
                            "pred_top3": pred_top3,
                            "pred_top2_pair": [int(pred[i, 0]), int(pred[i, 1])],
                            "pred_score_top1": pred_score_top1,
                            "pred_score_top2": pred_score_top2,
                            "pred_score_top3": pred_score_top3,
                            "real_top1": real_top1,
                            "real_top2": real_top2_idx,
                            "real_top3": real_top3_idx,
                            "real_top2_pair": [int(real[i, 0]), int(real[i, 1])],
                            "real_score_top1": real_top1_prob,
                            "real_score_top2": real_top2_prob,
                            "real_score_top3": real_top3_prob,
                            "pred_gap12": pred_score_top1 - pred_score_top2,
                            "pred_gap23": pred_score_top2 - pred_score_top3,
                            "real_gap12": real_top1_prob - real_top2_prob,
                            "real_gap23": real_top2_prob - real_top3_prob,
                            "top1_hit": int(pred_top1 == real_top1),
                            "top2_hit": int(pred_top2 == real_top2_idx),
                            "top3_hit": int(pred_top3 == real_top3_idx),
                            "any_hit_top2": any_hit_top2,
                            "any_hit_top3": any_hit_top3,
                            "pred_top3_hits_real_top1": int(pred_top3 == real_top1),
                            "pred_top3_hits_real_top2": int(pred_top3 == real_top2_idx),
                            "pred_top3_hits_real_top3": int(pred_top3 == real_top3_idx),
                            "confidence_top1": float(entry.confidence_top1[i].item()),
                            "confidence_top2": float(entry.confidence_top2[i].item()),
                            "confidence_sum_top2": float(entry.confidence_sum_top2[i].item()),
                            "confidence_margin_2_3": float(entry.confidence_margin_2_3[i].item()),
                            "real_router_probs": real_router_probs_list,
                            "real_top1_prob": real_top1_prob,
                            "real_top2_prob": real_top2_prob,
                            "real_top3_prob": real_top3_prob,
                            "real_top2_top3_gap": real_top2_top3_gap,
                        }
                    )

    def _overall_metrics(self, d: int) -> Dict:
        n = self._overall[d]["num_tokens"]
        if n == 0:
            return {"top1_exact_acc": 0.0, "top2_set_acc": 0.0, "top2_hit_rate": 0.0, "any_hit_rate": 0.0, "num_tokens": 0}
        return {
            "top1_exact_acc": self._overall[d]["top1_exact"] / n,
            "top2_set_acc": self._overall[d]["top2_set"] / n,
            "top2_hit_rate": self._overall[d]["top2_hit"] / n,
            "any_hit_rate": self._overall[d]["any_hit"] / n,
            "num_tokens": n,
        }

    def build_metrics_dict(self) -> Dict:
        out = {}
        for d, key in [(1, "distance_1"), (2, "distance_2")]:
            ov = self._overall_metrics(d)
            conf = {}
            total = ov["num_tokens"]
            for t in self.confidence_thresholds:
                k = str(t)
                s = self._selected[d][k]
                n = s["num_tokens"]
                if n == 0:
                    conf[k] = {
                        "coverage_ratio": 0.0,
                        "selected_top2_hit_rate": 0.0,
                        "selected_any_hit_rate": 0.0,
                        "selected_num_tokens": 0,
                    }
                else:
                    conf[k] = {
                        "coverage_ratio": float(n) / float(total) if total > 0 else 0.0,
                        "selected_top2_hit_rate": s["top2_hit"] / n,
                        "selected_any_hit_rate": s["any_hit"] / n,
                        "selected_num_tokens": n,
                    }
            out[key] = {"overall": ov, "confidence_thresholds": conf, **ov}
        return out

    def save(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = output_dir / "decode_predictor_metrics.json"
        metrics_path.write_text(json.dumps(self.build_metrics_dict(), ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
        if self.save_details:
            details_path = output_dir / "decode_predictor_details.jsonl"
            with details_path.open("w", encoding="utf-8") as f:
                for row in self._details:
                    f.write(json.dumps(row, ensure_ascii=True) + "\n")

    def print_summary(self) -> None:
        m = self.build_metrics_dict()
        print("[decode prediction accuracy]")
        for d in [1, 2]:
            key = f"distance_{d}"
            ov = m[key]["overall"]
            print(f"distance={d}:")
            print(f"  top1_exact_acc = {ov['top1_exact_acc']:.6f}")
            print(f"  top2_set_acc = {ov['top2_set_acc']:.6f}")
            print(f"  top2_hit_rate = {ov['top2_hit_rate']:.6f}")
            print(f"  any_hit_rate = {ov['any_hit_rate']:.6f}")
            print(f"  num_tokens = {ov['num_tokens']}")
