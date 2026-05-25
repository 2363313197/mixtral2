from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import DefaultDict, Dict, List, Optional

import torch


@dataclass
class PendingPrediction:
    source_layer_idx: int
    target_layer_idx: int
    distance: int
    pred_top2: torch.Tensor
    confidence_top1: torch.Tensor
    confidence_top2: torch.Tensor
    confidence_sum_top2: torch.Tensor
    confidence_margin_2_3: torch.Tensor


class PrefillExpertPredictionLogger:
    def __init__(self, num_layers: int, save_details: bool = False, confidence_thresholds: List[float] = None):
        self.num_layers = num_layers
        self.save_details = save_details
        self.current_prompt_id = "unknown"
        self.confidence_thresholds = confidence_thresholds or [0.0, 0.3, 0.5, 0.7]

        self._pending_by_target: DefaultDict[int, List[PendingPrediction]] = defaultdict(list)
        self._overall = {
            1: {"top1_exact": 0.0, "top2_set": 0.0, "top2_hit": 0.0, "any_hit": 0.0, "num_tokens": 0},
            2: {"top1_exact": 0.0, "top2_set": 0.0, "top2_hit": 0.0, "any_hit": 0.0, "num_tokens": 0},
        }
        self._selected = {
            1: {str(t): {"top1_exact": 0.0, "top2_set": 0.0, "top2_hit": 0.0, "any_hit": 0.0, "num_tokens": 0} for t in self.confidence_thresholds},
            2: {str(t): {"top1_exact": 0.0, "top2_set": 0.0, "top2_hit": 0.0, "any_hit": 0.0, "num_tokens": 0} for t in self.confidence_thresholds},
        }
        self._details: List[Dict] = []

    def start_prompt(self, prompt_id: str) -> None:
        self.current_prompt_id = prompt_id
        self._pending_by_target.clear()

    @torch.inference_mode()
    def record_predictions(self, source_layer_idx: int, hidden_states: torch.Tensor, current_router_probs: torch.Tensor, predictor) -> None:
        if hidden_states.dim() == 3:
            n = hidden_states.size(0) * hidden_states.size(1)
        else:
            n = hidden_states.size(0)
        source_layers = torch.full((n,), source_layer_idx, dtype=torch.long, device=hidden_states.device)
        pred = predictor.predict_top2(
            hidden_states=hidden_states,
            source_layers=source_layers,
            current_router_probs=current_router_probs,
        )

        for dist, target, top2_key, conf_key in [
            (1, source_layer_idx + 1, "pred_top2_next1", "confidence_next1"),
            (2, source_layer_idx + 2, "pred_top2_next2", "confidence_next2"),
        ]:
            if target >= self.num_layers:
                continue
            conf = pred[conf_key]
            self._pending_by_target[target].append(
                PendingPrediction(
                    source_layer_idx=source_layer_idx,
                    target_layer_idx=target,
                    distance=dist,
                    pred_top2=pred[top2_key].detach().cpu(),
                    confidence_top1=conf["confidence_top1"].detach().cpu(),
                    confidence_top2=conf["confidence_top2"].detach().cpu(),
                    confidence_sum_top2=conf["confidence_sum_top2"].detach().cpu(),
                    confidence_margin_2_3=conf["confidence_margin_2_3"].detach().cpu(),
                )
            )

    @torch.inference_mode()
    def consume_real_top2(self, target_layer_idx: int, real_top2: torch.Tensor, target_router_probs: Optional[torch.Tensor] = None) -> None:
        pending = self._pending_by_target.pop(target_layer_idx, [])
        if not pending:
            return
        real_cpu = real_top2.detach().cpu()
        probs_cpu = target_router_probs.detach().cpu() if target_router_probs is not None else None

        for entry in pending:
            n = min(entry.pred_top2.size(0), real_cpu.size(0))
            if n <= 0:
                continue
            pred = entry.pred_top2[:n]
            real = real_cpu[:n]
            c1 = entry.confidence_top1[:n]
            c2 = entry.confidence_top2[:n]
            cs = entry.confidence_sum_top2[:n]
            cm = entry.confidence_margin_2_3[:n]
            probs = probs_cpu[:n] if probs_cpu is not None else None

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
                self._selected[d][k]["top1_exact"] += float(top1_exact[mask].sum().item())
                self._selected[d][k]["top2_set"] += float(top2_set[mask].sum().item())
                self._selected[d][k]["top2_hit"] += float(top2_hit[mask].sum().item())
                self._selected[d][k]["any_hit"] += float(any_hit[mask].sum().item())
                self._selected[d][k]["num_tokens"] += cnt

            if self.save_details:
                for i in range(n):
                    row = {
                        "prompt_id": self.current_prompt_id,
                        "source_layer": entry.source_layer_idx,
                        "target_layer": entry.target_layer_idx,
                        "distance": d,
                        "token_idx": i,
                        "pred_top2": [int(pred[i,0]), int(pred[i,1])],
                        "real_top2": [int(real[i,0]), int(real[i,1])],
                        "confidence_top1": float(c1[i].item()),
                        "confidence_top2": float(c2[i].item()),
                        "confidence_sum_top2": float(cs[i].item()),
                        "confidence_margin_2_3": float(cm[i].item()),
                    }

                    if probs is not None:
                        p = probs[i].to(torch.float32)
                        v, idx = torch.topk(p, k=min(3, p.numel()), dim=-1)
                        real_top1_prob = float(p[int(real[i,0])].item())
                        real_top2_prob = float(p[int(real[i,1])].item())
                        real_top3_expert = int(idx[2].item()) if idx.numel() >= 3 else -1
                        real_top3_prob = float(v[2].item()) if v.numel() >= 3 else 0.0
                        row.update({
                            "real_router_probs": [float(x) for x in p.tolist()],
                            "real_top1_prob": real_top1_prob,
                            "real_top2_prob": real_top2_prob,
                            "real_top3_expert": real_top3_expert,
                            "real_top3_prob": real_top3_prob,
                            "real_top1_top2_gap": real_top1_prob - real_top2_prob,
                            "real_top2_top3_gap": real_top2_prob - real_top3_prob,
                        })

                    self._details.append(row)

    def _overall_metrics(self, d: int) -> Dict:
        n = self._overall[d]["num_tokens"]
        if n == 0:
            return {"top1_exact_acc":0.0,"top2_set_acc":0.0,"top2_hit_rate":0.0,"any_hit_rate":0.0,"num_tokens":0}
        return {
            "top1_exact_acc": self._overall[d]["top1_exact"]/n,
            "top2_set_acc": self._overall[d]["top2_set"]/n,
            "top2_hit_rate": self._overall[d]["top2_hit"]/n,
            "any_hit_rate": self._overall[d]["any_hit"]/n,
            "num_tokens": n,
        }

    def build_metrics_dict(self) -> Dict:
        out = {}
        for d,key in [(1,'distance_1'),(2,'distance_2')]:
            ov = self._overall_metrics(d)
            conf = {}
            total = ov["num_tokens"]
            for t in self.confidence_thresholds:
                k=str(t)
                s=self._selected[d][k]
                n=s["num_tokens"]
                if n==0:
                    conf[k]={
                        "coverage_ratio":0.0,
                        "selected_top1_exact_acc":0.0,
                        "selected_top2_set_acc":0.0,
                        "selected_top2_hit_rate":0.0,
                        "selected_any_hit_rate":0.0,
                        "selected_num_tokens":0,
                    }
                else:
                    conf[k]={
                        "coverage_ratio": float(n)/float(total) if total>0 else 0.0,
                        "selected_top1_exact_acc": s["top1_exact"]/n,
                        "selected_top2_set_acc": s["top2_set"]/n,
                        "selected_top2_hit_rate": s["top2_hit"]/n,
                        "selected_any_hit_rate": s["any_hit"]/n,
                        "selected_num_tokens": n,
                    }
            out[key]={
                "overall": ov,
                "confidence_thresholds": conf,
                # backward-compatible flat keys
                "top1_exact_acc": ov["top1_exact_acc"],
                "top2_set_acc": ov["top2_set_acc"],
                "top2_hit_rate": ov["top2_hit_rate"],
                "any_hit_rate": ov["any_hit_rate"],
                "num_tokens": ov["num_tokens"],
            }
        return out

    def save(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = output_dir / "prefill_predictor_metrics.json"
        metrics_path.write_text(json.dumps(self.build_metrics_dict(), ensure_ascii=True, indent=2)+"\n", encoding="utf-8")
        if self.save_details:
            details_path = output_dir / "prefill_predictor_details.jsonl"
            with details_path.open("w", encoding="utf-8") as f:
                for row in self._details:
                    f.write(json.dumps(row, ensure_ascii=True)+"\n")

    def print_summary(self) -> None:
        m = self.build_metrics_dict()
        print("[prefill prediction accuracy]")
        for d in [1,2]:
            key=f"distance_{d}"
            ov=m[key]["overall"]
            print(f"distance={d}:")
            print(f"  top1_exact_acc = {ov['top1_exact_acc']:.6f}")
            print(f"  top2_set_acc = {ov['top2_set_acc']:.6f}")
            print(f"  top2_hit_rate = {ov['top2_hit_rate']:.6f}")
            print(f"  any_hit_rate = {ov['any_hit_rate']:.6f}")
            print(f"  num_tokens = {ov['num_tokens']}")
