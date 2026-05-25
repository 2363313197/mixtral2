#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split, WeightedRandomSampler

import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.expert_predictor import ExpertPredictorMLP


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train prefill expert predictor offline")
    p.add_argument("--dataset-path", default="/root/autodl-tmp/prefill_predictor_dataset.pt")
    p.add_argument("--output-checkpoint", default="/root/autodl-tmp/prefill_expert_predictor.pt")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--num-layers", type=int, default=32)
    p.add_argument("--use-layer-embedding", action="store_true", default=True)
    p.add_argument("--layer-embedding-dim", type=int, default=64)
    p.add_argument("--use-current-router-probs", action="store_true", default=True)
    p.add_argument("--use-layer-specific-heads", action="store_true", default=True)

    # BCE-only is the default-recommended loss after ablation.
    p.add_argument("--lambda-top1-ce", type=float, default=0.0)
    p.add_argument("--lambda-top2-ce", type=float, default=0.0)
    p.add_argument("--lambda-kl", type=float, default=0.0)
    p.add_argument("--lambda-ranking", type=float, default=0.0)
    p.add_argument("--ranking-margin", type=float, default=0.2)

    p.add_argument("--layer-balanced-sampling", action="store_true")
    p.add_argument("--samples-per-layer", type=int, default=None)
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_multihot(top2: torch.Tensor, num_experts: int) -> torch.Tensor:
    out = torch.zeros((top2.size(0), num_experts), dtype=torch.float32)
    out.scatter_(1, top2.long(), 1.0)
    return out


def compute_metrics_from_logits(logits: torch.Tensor, real_top2: torch.Tensor) -> Dict[str, float]:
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


def ranking_loss(logits: torch.Tensor, labels_top2: torch.Tensor, margin: float) -> torch.Tensor:
    n, e = logits.shape
    true_mask = torch.zeros_like(logits, dtype=torch.bool)
    true_mask.scatter_(1, labels_top2.long(), True)
    pos = logits[true_mask].view(n, 2)
    neg = logits[~true_mask].view(n, e - 2)
    return torch.relu(margin - pos.unsqueeze(2) + neg.unsqueeze(1)).mean()


def dist_counts(name: str, layers: torch.Tensor) -> None:
    c = Counter(layers.tolist())
    print(f"[Info] {name} source_layer distribution: {dict(sorted(c.items()))}")


def build_train_loader(args, train_ds, train_source_layers):
    if not args.layer_balanced_sampling:
        return DataLoader(train_ds, batch_size=args.batch_size, shuffle=True), False

    c = Counter(train_source_layers.tolist())
    if any(v < 20 for v in c.values()):
        print("[Warn] Some source layers have very few training samples; balancing may be noisy.")

    weights = torch.tensor([1.0 / c[int(x)] for x in train_source_layers.tolist()], dtype=torch.double)
    num_samples = len(weights) if args.samples_per_layer is None else args.samples_per_layer * len(c)
    sampler = WeightedRandomSampler(weights=weights, num_samples=num_samples, replacement=True)
    return DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler), True


def batch_loss(args, out, y1_multi, y2_multi, l1_top2, l2_top2, fut1, fut2, bce, ce, kldiv):
    logits1 = out["logits_next1"]
    logits2 = out["logits_next2"]

    loss1 = bce(logits1, y1_multi)
    loss1 = loss1 + args.lambda_top1_ce * ce(logits1, l1_top2[:, 0].long())
    loss1 = loss1 + args.lambda_top2_ce * ce(logits1, l1_top2[:, 1].long())

    loss2 = bce(logits2, y2_multi)
    loss2 = loss2 + args.lambda_top1_ce * ce(logits2, l2_top2[:, 0].long())
    loss2 = loss2 + args.lambda_top2_ce * ce(logits2, l2_top2[:, 1].long())

    if fut1 is not None and fut2 is not None and args.lambda_kl > 0:
        loss1 = loss1 + args.lambda_kl * kldiv(torch.log_softmax(logits1, dim=-1), fut1)
        loss2 = loss2 + args.lambda_kl * kldiv(torch.log_softmax(logits2, dim=-1), fut2)

    if args.lambda_ranking > 0:
        rank = ranking_loss(logits1, l1_top2, args.ranking_margin) + ranking_loss(logits2, l2_top2, args.ranking_margin)
        return loss1 + loss2 + args.lambda_ranking * rank
    return loss1 + loss2


def evaluate(args, model, loader, device, bce, ce, kldiv):
    model.eval()
    total_loss = 0.0
    total_n = 0
    all1, all2, real1, real2 = [], [], [], []
    with torch.no_grad():
        for hidden, src_layers, cur_probs, fut1, fut2, l1_top2, l2_top2, y1, y2 in loader:
            hidden = hidden.to(device)
            src_layers = src_layers.to(device)
            cur_probs = cur_probs.to(device)
            l1_top2 = l1_top2.to(device)
            l2_top2 = l2_top2.to(device)
            y1 = y1.to(device)
            y2 = y2.to(device)
            fut1 = fut1.to(device) if fut1 is not None else None
            fut2 = fut2.to(device) if fut2 is not None else None

            out = model(hidden_states=hidden, source_layers=src_layers, current_router_probs=cur_probs)
            loss = batch_loss(args, out, y1, y2, l1_top2, l2_top2, fut1, fut2, bce, ce, kldiv)

            bs = hidden.size(0)
            total_loss += float(loss.item()) * bs
            total_n += bs
            all1.append(out["logits_next1"].detach().cpu())
            all2.append(out["logits_next2"].detach().cpu())
            real1.append(l1_top2.detach().cpu())
            real2.append(l2_top2.detach().cpu())

    vloss = total_loss / max(total_n, 1)
    d1 = compute_metrics_from_logits(torch.cat(all1, 0), torch.cat(real1, 0))
    d2 = compute_metrics_from_logits(torch.cat(all2, 0), torch.cat(real2, 0))
    return vloss, d1, d2


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] device={device}")

    data = torch.load(args.dataset_path, map_location="cpu")
    hidden = data["hidden_states"].to(torch.float32)
    src_layers = data["source_layers"].to(torch.long)
    cur_probs = data.get("current_router_probs", torch.zeros((hidden.size(0), 8))).to(torch.float32)
    l1_top2 = data["label_next1"].to(torch.long)
    l2_top2 = data["label_next2"].to(torch.long)

    fut1 = data.get("future_router_probs_next1", None)
    fut2 = data.get("future_router_probs_next2", None)
    if fut1 is not None:
        fut1 = fut1.to(torch.float32)
        fut2 = fut2.to(torch.float32)
    else:
        print("[Warn] Dataset has no future_router_probs_next1/next2; KL loss will be skipped.")

    n = hidden.size(0)
    hidden_dim = hidden.size(1)
    num_experts = 8
    y1 = to_multihot(l1_top2, num_experts)
    y2 = to_multihot(l2_top2, num_experts)

    if fut1 is None:
        fut1 = torch.zeros((n, num_experts), dtype=torch.float32)
        fut2 = torch.zeros((n, num_experts), dtype=torch.float32)

    dataset = TensorDataset(hidden, src_layers, cur_probs, fut1, fut2, l1_top2, l2_top2, y1, y2)

    val_size = max(1, int(n * args.val_ratio))
    if val_size >= n:
        val_size = n - 1
    train_size = n - val_size

    gen = torch.Generator().manual_seed(args.seed)
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=gen)

    train_idx = torch.tensor(train_ds.indices, dtype=torch.long)
    val_idx = torch.tensor(val_ds.indices, dtype=torch.long)
    train_layers = src_layers[train_idx]
    val_layers = src_layers[val_idx]
    dist_counts("train", train_layers)
    dist_counts("val", val_layers)

    train_loader, balanced = build_train_loader(args, train_ds, train_layers)
    print(f"[Info] layer_balanced_sampling={balanced}")
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = ExpertPredictorMLP(
        hidden_dim=hidden_dim,
        num_experts=num_experts,
        mlp_hidden_dim=512,
        num_layers=args.num_layers,
        use_layer_embedding=args.use_layer_embedding,
        layer_embedding_dim=args.layer_embedding_dim,
        use_current_router_probs=args.use_current_router_probs,
        use_layer_specific_heads=args.use_layer_specific_heads,
    ).to(device)

    bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss()
    kldiv = nn.KLDivLoss(reduction="batchmean")
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_loss = float("inf")
    best_val_metrics = {"val_loss": None, "distance_1": None, "distance_2": None}

    print(f"[Info] dataset_size={n}, train_size={train_size}, val_size={val_size}, hidden_dim={hidden_dim}")

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_n = 0
        for hidden_b, src_b, cur_b, fut1_b, fut2_b, l1_b, l2_b, y1_b, y2_b in train_loader:
            hidden_b = hidden_b.to(device)
            src_b = src_b.to(device)
            cur_b = cur_b.to(device)
            fut1_b = fut1_b.to(device)
            fut2_b = fut2_b.to(device)
            l1_b = l1_b.to(device)
            l2_b = l2_b.to(device)
            y1_b = y1_b.to(device)
            y2_b = y2_b.to(device)

            out = model(hidden_states=hidden_b, source_layers=src_b, current_router_probs=cur_b)
            loss = batch_loss(args, out, y1_b, y2_b, l1_b, l2_b, fut1_b, fut2_b, bce, ce, kldiv)

            optim.zero_grad()
            loss.backward()
            optim.step()

            bs = hidden_b.size(0)
            tr_loss += float(loss.item()) * bs
            tr_n += bs

        train_loss = tr_loss / max(tr_n, 1)
        val_loss, d1, d2 = evaluate(args, model, val_loader, device, bce, ce, kldiv)

        print(f"[Epoch {ep:03d}] train_loss={train_loss:.6f} val_loss={val_loss:.6f}")
        print(f"  distance=1 top1_exact_acc={d1['top1_exact_acc']:.6f} top2_set_acc={d1['top2_set_acc']:.6f} top2_hit_rate={d1['top2_hit_rate']:.6f} any_hit_rate={d1['any_hit_rate']:.6f}")
        print(f"  distance=2 top1_exact_acc={d2['top1_exact_acc']:.6f} top2_set_acc={d2['top2_set_acc']:.6f} top2_hit_rate={d2['top2_hit_rate']:.6f} any_hit_rate={d2['any_hit_rate']:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_metrics = {"val_loss": val_loss, "distance_1": d1, "distance_2": d2}
            ckpt = {
                "model_state_dict": model.state_dict(),
                "state_dict": model.state_dict(),
                "hidden_dim": hidden_dim,
                "num_experts": num_experts,
                "mlp_hidden_dim": 512,
                "num_layers": args.num_layers,
                "use_layer_embedding": True,
                "layer_embedding_dim": args.layer_embedding_dim,
                "use_current_router_probs": True,
                "use_layer_specific_heads": True,
                "lambda_top1_ce": args.lambda_top1_ce,
                "lambda_top2_ce": args.lambda_top2_ce,
                "lambda_kl": args.lambda_kl,
                "lambda_ranking": args.lambda_ranking,
                "ranking_margin": args.ranking_margin,
                "metrics": best_val_metrics,
            }
            out = Path(args.output_checkpoint)
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(ckpt, str(out))
            print(f"  [Info] Saved best checkpoint to: {out}")

    print("[Done] Training finished.")
    print(f"[Done] Best val_loss={best_val_loss:.6f}")


if __name__ == "__main__":
    main()
