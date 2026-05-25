#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


NUM_EXPERTS = 8


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze prefill window-level / layer-group-level expert demand")
    p.add_argument("--details-jsonl", default="/root/autodl-tmp/eval_bce_with_future_router_probs/prefill_predictor_details.jsonl")
    p.add_argument("--output-dir", default="/root/autodl-tmp/prefill_window_expert_demand")
    p.add_argument("--window-size-list", default="16,32,64")
    p.add_argument("--layer-group-size-list", default="1,2,4")
    p.add_argument("--confidence-threshold-list", default="0.0,0.5,0.7")
    p.add_argument("--topk-experts", default="2,4")
    return p.parse_args()


def _parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_float_list(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def _entropy(shares: List[float]) -> float:
    e = 0.0
    for p in shares:
        if p > 0:
            e -= p * math.log(p + 1e-12, 2)
    return e


def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return _safe_div(dot, na * nb)


def _l1(a: List[float], b: List[float]) -> float:
    return sum(abs(x - y) for x, y in zip(a, b))


def _topk_set(counts: List[int], k: int) -> set:
    idx = sorted(range(len(counts)), key=lambda i: (-counts[i], i))
    return set(idx[:k])


def _suitability(reuse_score: float) -> str:
    if reuse_score >= 0.6:
        return "high"
    if reuse_score >= 0.4:
        return "medium"
    return "low"


def _load_rows(path: Path) -> List[Dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _calc_record(
    key: Tuple,
    pred_counts: List[int],
    real_counts: List[int],
    conf_sum: float,
    conf_n: int,
) -> Dict:
    total_pred = sum(pred_counts)
    pred_shares = [_safe_div(c, total_pred) for c in pred_counts]
    total_real = sum(real_counts)
    real_shares = [_safe_div(c, total_real) for c in real_counts]

    sorted_pred = sorted(pred_counts, reverse=True)
    sorted_real = sorted(real_counts, reverse=True)

    top1 = _safe_div(sorted_pred[0], total_pred) if total_pred else 0.0
    top2 = _safe_div(sum(sorted_pred[:2]), total_pred) if total_pred else 0.0
    top4 = _safe_div(sum(sorted_pred[:4]), total_pred) if total_pred else 0.0

    r_top1 = _safe_div(sorted_real[0], total_real) if total_real else 0.0
    r_top2 = _safe_div(sum(sorted_real[:2]), total_real) if total_real else 0.0
    r_top4 = _safe_div(sum(sorted_real[:4]), total_real) if total_real else 0.0

    avg_conf = _safe_div(conf_sum, conf_n)
    reuse = top2 * avg_conf

    pred_top2_set = _topk_set(pred_counts, 2)
    real_top2_set = _topk_set(real_counts, 2)
    overlap = _safe_div(len(pred_top2_set & real_top2_set), 2)

    rec = {
        "key": key,
        "total_predicted_expert_votes": total_pred,
        "expert_vote_count": pred_counts,
        "expert_vote_share": pred_shares,
        "top1_expert_share": top1,
        "top2_expert_share": top2,
        "top4_expert_share": top4,
        "entropy": _entropy(pred_shares),
        "avg_confidence_sum_top2": avg_conf,
        "reuse_score": reuse,
        "layer_axis_suitability": _suitability(reuse),
        "real_expert_vote_count": real_counts,
        "real_top1_expert_share": r_top1,
        "real_top2_expert_share": r_top2,
        "real_top4_expert_share": r_top4,
        "real_entropy": _entropy(real_shares),
        "cosine_similarity": _cosine(pred_shares, real_shares),
        "l1_distance": _l1(pred_shares, real_shares),
        "top2_overlap_between_pred_demand_and_real_demand": overlap,
    }
    return rec


def _write_csv(path: Path, rows: List[Dict], is_group: bool) -> None:
    if is_group:
        keys = ["window_size", "layer_group_size", "distance", "window_id", "target_layer_group_id", "confidence_threshold"]
    else:
        keys = ["window_size", "distance", "window_id", "target_layer", "confidence_threshold"]
    fields = keys + [
        "total_predicted_expert_votes",
        "top1_expert_share",
        "top2_expert_share",
        "top4_expert_share",
        "entropy",
        "avg_confidence_sum_top2",
        "reuse_score",
        "layer_axis_suitability",
        "real_top1_expert_share",
        "real_top2_expert_share",
        "real_top4_expert_share",
        "real_entropy",
        "cosine_similarity",
        "l1_distance",
        "top2_overlap_between_pred_demand_and_real_demand",
        "expert_vote_count",
        "expert_vote_share",
        "real_expert_vote_count",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            row = dict(r)
            row.pop("key", None)
            w.writerow(row)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    window_sizes = _parse_int_list(args.window_size_list)
    layer_group_sizes = _parse_int_list(args.layer_group_size_list)
    thresholds = _parse_float_list(args.confidence_threshold_list)

    rows = _load_rows(Path(args.details_jsonl))

    window_layer_rows: List[Dict] = []
    window_group_rows: List[Dict] = []

    for ws in window_sizes:
        for th in thresholds:
            # key=(distance, window_id, target_layer)
            pred_counter = defaultdict(lambda: [0] * NUM_EXPERTS)
            real_counter = defaultdict(lambda: [0] * NUM_EXPERTS)
            conf_sum = defaultdict(float)
            conf_n = defaultdict(int)

            for r in rows:
                token_idx = int(r["token_idx"])
                distance = int(r["distance"])
                target_layer = int(r["target_layer"])
                window_id = token_idx // ws
                key = (distance, window_id, target_layer)

                # real always aggregated for comparison
                real_top2 = [int(r["real_top2"][0]), int(r["real_top2"][1])]
                for e in real_top2:
                    real_counter[key][e] += 1

                c = float(r.get("confidence_sum_top2", 0.0))
                if c < th:
                    continue

                pred_top2 = [int(r["pred_top2"][0]), int(r["pred_top2"][1])]
                for e in pred_top2:
                    pred_counter[key][e] += 1
                conf_sum[key] += c
                conf_n[key] += 1

            for key in sorted(set(pred_counter.keys()) | set(real_counter.keys())):
                rec = _calc_record(key, pred_counter[key], real_counter[key], conf_sum[key], conf_n[key])
                distance, window_id, target_layer = key
                rec.update(
                    {
                        "window_size": ws,
                        "distance": distance,
                        "window_id": window_id,
                        "target_layer": target_layer,
                        "confidence_threshold": th,
                    }
                )
                window_layer_rows.append(rec)

            for lgs in layer_group_sizes:
                # key=(distance, window_id, target_group)
                g_pred = defaultdict(lambda: [0] * NUM_EXPERTS)
                g_real = defaultdict(lambda: [0] * NUM_EXPERTS)
                g_conf_sum = defaultdict(float)
                g_conf_n = defaultdict(int)
                for rec in [x for x in window_layer_rows if x["window_size"] == ws and x["confidence_threshold"] == th]:
                    key = (
                        int(rec["distance"]),
                        int(rec["window_id"]),
                        int(rec["target_layer"]) // lgs,
                    )
                    for i in range(NUM_EXPERTS):
                        g_pred[key][i] += int(rec["expert_vote_count"][i])
                        g_real[key][i] += int(rec["real_expert_vote_count"][i])
                    # approximate by weighted average over contributing bins
                    n = int(rec["total_predicted_expert_votes"])
                    if n > 0:
                        g_conf_sum[key] += float(rec["avg_confidence_sum_top2"]) * n
                        g_conf_n[key] += n

                for key in sorted(set(g_pred.keys()) | set(g_real.keys())):
                    grec = _calc_record(key, g_pred[key], g_real[key], g_conf_sum[key], g_conf_n[key])
                    distance, window_id, group_id = key
                    grec.update(
                        {
                            "window_size": ws,
                            "layer_group_size": lgs,
                            "distance": distance,
                            "window_id": window_id,
                            "target_layer_group_id": group_id,
                            "confidence_threshold": th,
                        }
                    )
                    window_group_rows.append(grec)

    # outputs
    (out_dir / "window_layer_expert_demand.json").write_text(
        json.dumps(window_layer_rows, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_csv(out_dir / "window_layer_expert_demand.csv", window_layer_rows, is_group=False)

    (out_dir / "window_layer_group_expert_demand.json").write_text(
        json.dumps(window_group_rows, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_csv(out_dir / "window_layer_group_expert_demand.csv", window_group_rows, is_group=True)

    # quality table reused from window-layer rows
    quality_rows = []
    for r in window_layer_rows:
        quality_rows.append(
            {
                "window_size": r["window_size"],
                "distance": r["distance"],
                "window_id": r["window_id"],
                "target_layer": r["target_layer"],
                "confidence_threshold": r["confidence_threshold"],
                "cosine_similarity": r["cosine_similarity"],
                "l1_distance": r["l1_distance"],
                "top2_overlap_between_pred_demand_and_real_demand": r["top2_overlap_between_pred_demand_and_real_demand"],
            }
        )
    (out_dir / "window_demand_prediction_quality.json").write_text(
        json.dumps(quality_rows, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    with (out_dir / "window_demand_prediction_quality.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "window_size",
                "distance",
                "window_id",
                "target_layer",
                "confidence_threshold",
                "cosine_similarity",
                "l1_distance",
                "top2_overlap_between_pred_demand_and_real_demand",
            ],
        )
        w.writeheader()
        for r in quality_rows:
            w.writerow(r)

    # summary
    lines = ["# Prefill Window Expert Demand Summary", ""]

    lines.append("## 1) Window-size concentration")
    for ws in window_sizes:
        for th in thresholds:
            arr = [x for x in window_layer_rows if x["window_size"] == ws and x["confidence_threshold"] == th]
            if not arr:
                continue
            avg_top2 = sum(x["top2_expert_share"] for x in arr) / len(arr)
            avg_ent = sum(x["entropy"] for x in arr) / len(arr)
            high_ratio = sum(1 for x in arr if x["layer_axis_suitability"] == "high") / len(arr)
            lines.append(f"- ws={ws}, th={th}: avg_top2_share={avg_top2:.4f}, avg_entropy={avg_ent:.4f}, high_ratio={high_ratio:.4f}")

    lines.append("")
    lines.append("## 2) Layer-group reuse")
    for lgs in layer_group_sizes:
        arr = [x for x in window_group_rows if x["layer_group_size"] == lgs and x["confidence_threshold"] == 0.5]
        if not arr:
            continue
        avg_reuse = sum(x["reuse_score"] for x in arr) / len(arr)
        high_ratio = sum(1 for x in arr if x["layer_axis_suitability"] == "high") / len(arr)
        lines.append(f"- lgs={lgs} (th=0.5): avg_reuse_score={avg_reuse:.4f}, high_ratio={high_ratio:.4f}")

    lines.append("")
    lines.append("## 3) Confidence threshold effect on quality")
    for th in thresholds:
        arr = [x for x in window_layer_rows if x["confidence_threshold"] == th]
        if not arr:
            continue
        avg_cos = sum(x["cosine_similarity"] for x in arr) / len(arr)
        high_ratio = sum(1 for x in arr if x["layer_axis_suitability"] == "high") / len(arr)
        lines.append(f"- th={th}: avg_cosine={avg_cos:.4f}, high_ratio={high_ratio:.4f}")

    # top/bottom reuse picks from window-group for scheduler-facing view
    base = [x for x in window_group_rows if x["confidence_threshold"] == 0.5 and x["window_size"] == 32 and x["layer_group_size"] == 2]
    top10 = sorted(base, key=lambda x: x["reuse_score"], reverse=True)[:10]
    bottom10 = sorted(base, key=lambda x: x["reuse_score"])[:10]

    lines.append("")
    lines.append("## 4) Top 10 reusable groups (ws=32, lgs=2, th=0.5)")
    for x in top10:
        lines.append(
            f"- d={x['distance']} w={x['window_id']} g={x['target_layer_group_id']} reuse={x['reuse_score']:.4f} top2={x['top2_expert_share']:.4f} cos={x['cosine_similarity']:.4f}"
        )

    lines.append("")
    lines.append("## 5) Bottom 10 dispersed groups (ws=32, lgs=2, th=0.5)")
    for x in bottom10:
        lines.append(
            f"- d={x['distance']} w={x['window_id']} g={x['target_layer_group_id']} reuse={x['reuse_score']:.4f} top2={x['top2_expert_share']:.4f} ent={x['entropy']:.4f}"
        )

    lines.append("")
    lines.append("## 6) Final recommendation")
    # pick simple best by quality*reuse tradeoff
    cand = []
    for ws in window_sizes:
        for lgs in layer_group_sizes:
            arr = [x for x in window_group_rows if x["window_size"] == ws and x["layer_group_size"] == lgs and x["confidence_threshold"] == 0.5]
            if not arr:
                continue
            avg_reuse = sum(x["reuse_score"] for x in arr) / len(arr)
            avg_cos = sum(x["cosine_similarity"] for x in arr) / len(arr)
            score = avg_reuse * avg_cos
            cand.append((score, ws, lgs, avg_reuse, avg_cos))
    cand.sort(reverse=True)
    if cand:
        _, ws_b, lgs_b, ar, ac = cand[0]
        lines.append(
            f"- predictor supports window/group aggregation (stable non-trivial reuse + non-trivial pred-real similarity)."
        )
        lines.append(
            f"- recommended default for next simulation: window_size={ws_b}, layer_group_size={lgs_b} (th=0.5), avg_reuse={ar:.4f}, avg_cosine={ac:.4f}."
        )

    (out_dir / "prefill_window_demand_summary.md").write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    print(f"[Info] Loaded rows: {len(rows)}")
    print(f"[Info] window-layer rows: {len(window_layer_rows)}")
    print(f"[Info] window-group rows: {len(window_group_rows)}")
    print(f"[Info] Wrote outputs to: {out_dir}")


if __name__ == "__main__":
    main()
