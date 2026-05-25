#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path
from typing import Dict

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split, WeightedRandomSampler

import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.expert_predictor import ExpertPredictorMLP


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train decode expert predictor (BCE-only)")
    p.add_argument("--dataset-path", default="/root/autodl-tmp/decode_predictor_dataset.pt")
    p.add_argument("--output-checkpoint", default="/root/autodl-tmp/decode_expert_predictor_bce.pt")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-layers", type=int, default=32)
    p.add_argument("--layer-embedding-dim", type=int, default=64)
    p.add_argument("--layer-balanced-sampling", action="store_true")
    p.add_argument("--use-decode-history", action="store_true")
    p.add_argument("--use-prev-router-probs", action="store_true")
    p.add_argument("--use-prev-top2-multihot", action="store_true")
    p.add_argument("--use-recent-usage-w4", action="store_true")
    p.add_argument("--use-recent-usage-w8", action="store_true")
    p.add_argument("--use-prev-router-window-w4", action="store_true")
    p.add_argument("--use-prev-top2-window-w4", action="store_true")
    p.add_argument("--top2-positive-weight", type=float, default=1.0)
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_multihot(top2: torch.Tensor, num_experts: int) -> torch.Tensor:
    out = torch.zeros((top2.size(0), num_experts), dtype=torch.float32)
    out.scatter_(1, top2.long(), 1.0)
    return out


def compute_metrics(logits: torch.Tensor, real_top2: torch.Tensor) -> Dict[str, float]:
    pred_top2 = torch.topk(logits, k=2, dim=-1).indices
    top1_exact = (pred_top2[:, 0] == real_top2[:, 0]).float()
    top2_set = (torch.sort(pred_top2, dim=-1).values == torch.sort(real_top2, dim=-1).values).all(dim=-1).float()
    hits = (pred_top2.unsqueeze(2) == real_top2.unsqueeze(1)).any(dim=2).float()
    top2_hit = hits.sum(dim=1) / 2.0
    any_hit = (hits.sum(dim=1) > 0).float()
    return {
        "top1_exact_acc": float(top1_exact.mean().item()),
        "top2_set_acc": float(top2_set.mean().item()),
        "top2_hit_rate": float(top2_hit.mean().item()),
        "any_hit_rate": float(any_hit.mean().item()),
    }


def confidence_metrics(logits: torch.Tensor, real_top2: torch.Tensor, thresholds=(0.5, 0.7)) -> Dict[str, Dict]:
    probs = torch.softmax(logits, dim=-1)
    top3_prob, top3_idx = torch.topk(probs, k=3, dim=-1)
    pred_top2 = top3_idx[:, :2]
    cs = top3_prob[:, 0] + top3_prob[:, 1]
    hits = (pred_top2.unsqueeze(2) == real_top2.unsqueeze(1)).any(dim=2).float()
    top2_hit = hits.sum(dim=1) / 2.0
    any_hit = (hits.sum(dim=1) > 0).float()
    out = {}
    total = logits.size(0)
    for t in thresholds:
        m = cs >= t
        n = int(m.sum().item())
        if n == 0:
            out[str(t)] = {
                "coverage_ratio": 0.0,
                "selected_top2_hit_rate": 0.0,
                "selected_any_hit_rate": 0.0,
                "selected_num_tokens": 0,
            }
        else:
            out[str(t)] = {
                "coverage_ratio": float(n) / float(total),
                "selected_top2_hit_rate": float(top2_hit[m].mean().item()),
                "selected_any_hit_rate": float(any_hit[m].mean().item()),
                "selected_num_tokens": n,
            }
    return out


def build_train_loader(args, train_ds, train_source_layers):
    if not args.layer_balanced_sampling:
        return DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    c = Counter(train_source_layers.tolist())
    weights = torch.tensor([1.0 / c[int(x)] for x in train_source_layers.tolist()], dtype=torch.double)
    sampler = WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)
    return DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler)


def _get_hist_feature(d: Dict, key: str, n: int, num_experts: int) -> torch.Tensor:
    x = d.get(key)
    if x is None:
        return torch.zeros((n, num_experts), dtype=torch.float32)
    return x.to(torch.float32)


def _get_window_feature(d: Dict, key: str, n: int, num_experts: int) -> torch.Tensor:
    x = d.get(key)
    if x is None:
        return torch.zeros((n, 4, num_experts), dtype=torch.float32)
    x = x.to(torch.float32)
    if x.dim() == 2 and x.size(1) == 4 * num_experts:
        return x.reshape(n, 4, num_experts)
    return x


def weighted_bce_loss(logits: torch.Tensor, y_multihot: torch.Tensor, labels_top2: torch.Tensor, top2_positive_weight: float) -> torch.Tensor:
    base = torch.nn.functional.binary_cross_entropy_with_logits(logits, y_multihot, reduction="none")
    if top2_positive_weight <= 1.0:
        return base.mean()
    weights = torch.ones_like(base)
    idx = labels_top2[:, 1].long().unsqueeze(1)
    weights.scatter_(1, idx, top2_positive_weight)
    return (base * weights).mean()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] device={device}")

    d = torch.load(args.dataset_path, map_location="cpu")
    hidden = d["hidden_states"].to(torch.float32)
    source_layers = d["source_layers"].to(torch.long)
    cur_probs = d["current_router_probs"].to(torch.float32)
    label1 = d["label_next1"].to(torch.long)
    label2 = d["label_next2"].to(torch.long)

    n = hidden.size(0)
    hidden_dim = hidden.size(1)
    num_experts = 8

    prev_rp = _get_hist_feature(d, "prev_same_layer_router_probs", n, num_experts)
    prev_t2 = _get_hist_feature(d, "prev_same_layer_top2_multihot", n, num_experts)
    rw4 = _get_hist_feature(d, "recent_same_layer_expert_usage_w4", n, num_experts)
    rw8 = _get_hist_feature(d, "recent_same_layer_expert_usage_w8", n, num_experts)
    pprw4 = _get_window_feature(d, "prev_same_layer_router_probs_w4", n, num_experts)
    pt2w4 = _get_window_feature(d, "prev_same_layer_top2_multihot_w4", n, num_experts)

    y1 = to_multihot(label1, num_experts)
    y2 = to_multihot(label2, num_experts)
    ds = TensorDataset(hidden, source_layers, cur_probs, prev_rp, prev_t2, rw4, rw8, pprw4, pt2w4, label1, label2, y1, y2)

    val_size = max(1, int(n * args.val_ratio))
    if val_size >= n:
        val_size = n - 1
    train_size = n - val_size

    gen = torch.Generator().manual_seed(args.seed)
    train_ds, val_ds = random_split(ds, [train_size, val_size], generator=gen)
    train_idx = torch.tensor(train_ds.indices, dtype=torch.long)
    train_layers = source_layers[train_idx]
    train_loader = build_train_loader(args, train_ds, train_layers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = ExpertPredictorMLP(
        hidden_dim=hidden_dim,
        num_experts=num_experts,
        mlp_hidden_dim=512,
        num_layers=args.num_layers,
        use_layer_embedding=True,
        layer_embedding_dim=args.layer_embedding_dim,
        use_current_router_probs=True,
        use_layer_specific_heads=True,
        use_decode_history=args.use_decode_history,
        use_prev_router_probs=args.use_prev_router_probs,
        use_prev_top2_multihot=args.use_prev_top2_multihot,
        use_recent_usage_w4=args.use_recent_usage_w4,
        use_recent_usage_w8=args.use_recent_usage_w8,
        use_prev_router_window_w4=args.use_prev_router_window_w4,
        use_prev_top2_window_w4=args.use_prev_top2_window_w4,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_loss = float("inf")
    best_val_metrics = {}

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_n = 0
        for h, sl, cp, ppr, pt2, u4, u8, pprw4, pt2w4, l1, l2, yy1, yy2 in train_loader:
            h = h.to(device)
            sl = sl.to(device)
            cp = cp.to(device)
            ppr = ppr.to(device)
            pt2 = pt2.to(device)
            u4 = u4.to(device)
            u8 = u8.to(device)
            pprw4 = pprw4.to(device)
            pt2w4 = pt2w4.to(device)
            l1 = l1.to(device)
            l2 = l2.to(device)
            yy1 = yy1.to(device)
            yy2 = yy2.to(device)
            out = model(
                hidden_states=h,
                source_layers=sl,
                current_router_probs=cp,
                prev_same_layer_router_probs=ppr,
                prev_same_layer_top2_multihot=pt2,
                recent_same_layer_expert_usage_w4=u4,
                recent_same_layer_expert_usage_w8=u8,
                prev_same_layer_router_probs_w4=pprw4,
                prev_same_layer_top2_multihot_w4=pt2w4,
            )
            loss = weighted_bce_loss(out["logits_next1"], yy1, l1, args.top2_positive_weight) + weighted_bce_loss(out["logits_next2"], yy2, l2, args.top2_positive_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            bs = h.size(0)
            tr_loss += float(loss.item()) * bs
            tr_n += bs

        model.eval()
        vloss = 0.0
        vn = 0
        all_logits1, all_logits2 = [], []
        all_real1, all_real2 = [], []
        with torch.no_grad():
            for h, sl, cp, ppr, pt2, u4, u8, pprw4, pt2w4, l1, l2, yy1, yy2 in val_loader:
                h = h.to(device)
                sl = sl.to(device)
                cp = cp.to(device)
                ppr = ppr.to(device)
                pt2 = pt2.to(device)
                u4 = u4.to(device)
                u8 = u8.to(device)
                pprw4 = pprw4.to(device)
                pt2w4 = pt2w4.to(device)
                l1 = l1.to(device)
                l2 = l2.to(device)
                yy1 = yy1.to(device)
                yy2 = yy2.to(device)
                out = model(
                    hidden_states=h,
                    source_layers=sl,
                    current_router_probs=cp,
                    prev_same_layer_router_probs=ppr,
                    prev_same_layer_top2_multihot=pt2,
                    recent_same_layer_expert_usage_w4=u4,
                    recent_same_layer_expert_usage_w8=u8,
                    prev_same_layer_router_probs_w4=pprw4,
                    prev_same_layer_top2_multihot_w4=pt2w4,
                )
                loss = weighted_bce_loss(out["logits_next1"], yy1, l1, args.top2_positive_weight) + weighted_bce_loss(out["logits_next2"], yy2, l2, args.top2_positive_weight)
                bs = h.size(0)
                vloss += float(loss.item()) * bs
                vn += bs
                all_logits1.append(out["logits_next1"].detach().cpu())
                all_logits2.append(out["logits_next2"].detach().cpu())
                all_real1.append(l1.detach().cpu())
                all_real2.append(l2.detach().cpu())

        tr = tr_loss / max(tr_n, 1)
        va = vloss / max(vn, 1)
        lg1 = torch.cat(all_logits1, 0)
        lg2 = torch.cat(all_logits2, 0)
        rr1 = torch.cat(all_real1, 0)
        rr2 = torch.cat(all_real2, 0)
        m1 = compute_metrics(lg1, rr1)
        m2 = compute_metrics(lg2, rr2)
        c1 = confidence_metrics(lg1, rr1, thresholds=(0.5, 0.7))
        c2 = confidence_metrics(lg2, rr2, thresholds=(0.5, 0.7))

        print(f"[Epoch {ep}] train_loss={tr:.6f} val_loss={va:.6f}")
        print(f"  distance=1 top1_exact_acc={m1['top1_exact_acc']:.6f} top2_set_acc={m1['top2_set_acc']:.6f} top2_hit_rate={m1['top2_hit_rate']:.6f} any_hit_rate={m1['any_hit_rate']:.6f}")
        print(f"  distance=2 top1_exact_acc={m2['top1_exact_acc']:.6f} top2_set_acc={m2['top2_set_acc']:.6f} top2_hit_rate={m2['top2_hit_rate']:.6f} any_hit_rate={m2['any_hit_rate']:.6f}")
        for t in ["0.5", "0.7"]:
            print(f"  d1 threshold={t} coverage_ratio={c1[t]['coverage_ratio']:.6f} selected_top2_hit_rate={c1[t]['selected_top2_hit_rate']:.6f} selected_any_hit_rate={c1[t]['selected_any_hit_rate']:.6f} selected_num_tokens={c1[t]['selected_num_tokens']}")
            print(f"  d2 threshold={t} coverage_ratio={c2[t]['coverage_ratio']:.6f} selected_top2_hit_rate={c2[t]['selected_top2_hit_rate']:.6f} selected_any_hit_rate={c2[t]['selected_any_hit_rate']:.6f} selected_num_tokens={c2[t]['selected_num_tokens']}")

        if va < best_val_loss:
            best_val_loss = va
            best_val_metrics = {"val_loss": va, "distance_1": m1, "distance_2": m2, "confidence_distance_1": c1, "confidence_distance_2": c2}

    ckpt = {
        "model_state_dict": model.state_dict(),
        "state_dict": model.state_dict(),
        "stage": "decode",
        "hidden_dim": hidden_dim,
        "num_experts": 8,
        "mlp_hidden_dim": 512,
        "num_layers": 32,
        "use_layer_embedding": True,
        "layer_embedding_dim": args.layer_embedding_dim,
        "use_current_router_probs": True,
        "use_layer_specific_heads": True,
        "use_decode_history": bool(args.use_decode_history),
        "use_prev_router_probs": bool(args.use_prev_router_probs),
        "use_prev_top2_multihot": bool(args.use_prev_top2_multihot),
        "use_recent_usage_w4": bool(args.use_recent_usage_w4),
        "use_recent_usage_w8": bool(args.use_recent_usage_w8),
        "use_prev_router_window_w4": bool(args.use_prev_router_window_w4),
        "use_prev_top2_window_w4": bool(args.use_prev_top2_window_w4),
        "top2_positive_weight": float(args.top2_positive_weight),
        "loss_type": "weighted_bce" if float(args.top2_positive_weight) != 1.0 else "bce_only",
        "metrics": best_val_metrics,
    }
    out = Path(args.output_checkpoint)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, str(out))
    print(f"[Info] Saved decode predictor checkpoint to: {out}")


if __name__ == "__main__":
    main()
