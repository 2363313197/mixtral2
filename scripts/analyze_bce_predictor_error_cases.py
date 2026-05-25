#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze BCE-only predictor error cases")
    p.add_argument(
        "--details-jsonl",
        default="/root/autodl-tmp/eval_loss_ablation_bce/prefill_predictor_details.jsonl",
    )
    p.add_argument(
        "--metrics-json",
        default="/root/autodl-tmp/eval_loss_ablation_bce/prefill_predictor_metrics.json",
    )
    p.add_argument(
        "--output-dir",
        default="/root/autodl-tmp/bce_predictor_error_analysis",
    )
    p.add_argument("--exclude-source-layer", type=int, default=30)
    p.add_argument("--exclude-target-layer", type=int, default=31)
    return p.parse_args()


def _safe_div(a: float, b: int) -> float:
    return float(a) / float(b) if b > 0 else 0.0


def _metrics(rows: List[Dict]) -> Dict:
    n = len(rows)
    if n == 0:
        return {
            "num_tokens": 0,
            "top1_exact_acc": 0.0,
            "top2_set_acc": 0.0,
            "top2_hit_rate": 0.0,
            "any_hit_rate": 0.0,
        }

    top1_exact = top2_set = top2_hit = any_hit = 0.0
    for r in rows:
        pred = r["pred_top2"]
        real = r["real_top2"]
        h1 = real[0] in pred
        h2 = real[1] in pred
        top1_exact += float(pred[0] == real[0])
        top2_set += float(set(pred) == set(real))
        top2_hit += 0.5 * (int(h1) + int(h2))
        any_hit += float(h1 or h2)
    return {
        "num_tokens": n,
        "top1_exact_acc": _safe_div(top1_exact, n),
        "top2_set_acc": _safe_div(top2_set, n),
        "top2_hit_rate": _safe_div(top2_hit, n),
        "any_hit_rate": _safe_div(any_hit, n),
    }


def _coverage_and_conf(rows: List[Dict]) -> Dict:
    n = len(rows)
    if n == 0:
        return {
            "num_tokens": 0,
            "real_top1_covered_by_pred_top2_rate": 0.0,
            "real_top2_covered_by_pred_top2_rate": 0.0,
            "avg_confidence_sum_top2": 0.0,
            "avg_confidence_margin_2_3": 0.0,
        }
    c1 = c2 = 0
    csum = cmargin = 0.0
    for r in rows:
        pred = r["pred_top2"]
        real = r["real_top2"]
        c1 += int(real[0] in pred)
        c2 += int(real[1] in pred)
        csum += float(r.get("confidence_sum_top2", 0.0))
        cmargin += float(r.get("confidence_margin_2_3", 0.0))
    return {
        "num_tokens": n,
        "real_top1_covered_by_pred_top2_rate": _safe_div(c1, n),
        "real_top2_covered_by_pred_top2_rate": _safe_div(c2, n),
        "avg_confidence_sum_top2": _safe_div(csum, n),
        "avg_confidence_margin_2_3": _safe_div(cmargin, n),
    }


def _dist(counter: Counter) -> List[Dict]:
    total = sum(counter.values())
    rows = []
    for k, v in sorted(counter.items(), key=lambda x: (-x[1], x[0])):
        rows.append({"expert_id": int(k), "count": int(v), "rate": _safe_div(v, total)})
    return rows


def _write_csv(path: Path, rows: List[Dict], fieldnames: List[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict] = []
    with Path(args.details_jsonl).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    by_d = {1: [], 2: []}
    for r in rows:
        d = int(r["distance"])
        if d in by_d:
            by_d[d].append(r)

    # 1) overall with/without last layer
    overall = {"all_layers": {}, "exclude_source30_target31": {}}
    for d in [1, 2]:
        all_rows = by_d[d]
        ex_rows = [
            r for r in all_rows
            if not (int(r["source_layer"]) == args.exclude_source_layer and int(r["target_layer"]) == args.exclude_target_layer)
        ]
        overall["all_layers"][f"distance_{d}"] = _metrics(all_rows)
        overall["exclude_source30_target31"][f"distance_{d}"] = _metrics(ex_rows)

    (out_dir / "overall_with_without_last_layer.json").write_text(
        json.dumps(overall, ensure_ascii=True, indent=2) + "\n", encoding="utf-8"
    )
    md_lines = []
    for group in ["all_layers", "exclude_source30_target31"]:
        md_lines.append(f"## {group}")
        for d in [1, 2]:
            m = overall[group][f"distance_{d}"]
            md_lines.append(f"### distance={d}")
            md_lines.append(f"- num_tokens: {m['num_tokens']}")
            md_lines.append(f"- top1_exact_acc: {m['top1_exact_acc']:.6f}")
            md_lines.append(f"- top2_set_acc: {m['top2_set_acc']:.6f}")
            md_lines.append(f"- top2_hit_rate: {m['top2_hit_rate']:.6f}")
            md_lines.append(f"- any_hit_rate: {m['any_hit_rate']:.6f}")
    (out_dir / "overall_with_without_last_layer.md").write_text("\n".join(md_lines).strip() + "\n", encoding="utf-8")

    # 2) layer30->31 analysis (distance=1)
    d1 = by_d[1]
    focus = [r for r in d1 if int(r["source_layer"]) == 30 and int(r["target_layer"]) == 31]
    others = [r for r in d1 if int(r["source_layer"]) != 30]

    focus_m = _metrics(focus)
    focus_c = _coverage_and_conf(focus)
    other_m = _metrics(others)
    other_c = _coverage_and_conf(others)

    pred_dist = Counter()
    real1_dist = Counter()
    real2_dist = Counter()
    for r in focus:
        pred_dist.update(r["pred_top2"])
        real1_dist.update([r["real_top2"][0]])
        real2_dist.update([r["real_top2"][1]])

    layer_analysis = {
        "focus_layer_pair": {"source_layer": 30, "target_layer": 31, "distance": 1},
        "focus_metrics": {**focus_m, **focus_c},
        "other_source_layers_avg_metrics": {**other_m, **other_c},
        "delta_focus_minus_others": {
            k: float({**focus_m, **focus_c}[k] - {**other_m, **other_c}[k])
            for k in [
                "top1_exact_acc",
                "top2_set_acc",
                "top2_hit_rate",
                "any_hit_rate",
                "real_top1_covered_by_pred_top2_rate",
                "real_top2_covered_by_pred_top2_rate",
                "avg_confidence_sum_top2",
                "avg_confidence_margin_2_3",
            ]
        },
        "pred_expert_distribution": _dist(pred_dist),
        "real_top1_expert_distribution": _dist(real1_dist),
        "real_top2_expert_distribution": _dist(real2_dist),
    }
    (out_dir / "layer30_target31_analysis.json").write_text(
        json.dumps(layer_analysis, ensure_ascii=True, indent=2) + "\n", encoding="utf-8"
    )
    md = []
    md.append("## layer30->31 (distance=1)")
    for k, v in layer_analysis["focus_metrics"].items():
        md.append(f"- focus_{k}: {v:.6f}" if isinstance(v, float) else f"- focus_{k}: {v}")
    for k, v in layer_analysis["other_source_layers_avg_metrics"].items():
        md.append(f"- others_{k}: {v:.6f}" if isinstance(v, float) else f"- others_{k}: {v}")
    for k, v in layer_analysis["delta_focus_minus_others"].items():
        md.append(f"- delta_{k}: {v:+.6f}")
    (out_dir / "layer30_target31_analysis.md").write_text("\n".join(md).strip() + "\n", encoding="utf-8")

    # 3) real top2 missing analysis
    summary = {}
    by_layer_rows = []
    by_expert_rows = []
    for d in [1, 2]:
        drows = by_d[d]
        n = len(drows)
        top1_cov = top2_cov = miss = 0
        miss_by_source = defaultdict(int)
        miss_by_target = defaultdict(int)
        miss_by_expert = defaultdict(int)
        total_by_source = defaultdict(int)
        total_by_target = defaultdict(int)
        total_by_expert = defaultdict(int)

        for r in drows:
            pred = r["pred_top2"]
            real = r["real_top2"]
            h1 = real[0] in pred
            h2 = real[1] in pred
            top1_cov += int(h1)
            top2_cov += int(h2)
            src = int(r["source_layer"])
            tgt = int(r["target_layer"])
            exp2 = int(real[1])
            total_by_source[src] += 1
            total_by_target[tgt] += 1
            total_by_expert[exp2] += 1
            if not h2:
                miss += 1
                miss_by_source[src] += 1
                miss_by_target[tgt] += 1
                miss_by_expert[exp2] += 1

        summary[f"distance_{d}"] = {
            "num_tokens": n,
            "real_top1_covered_by_pred_top2_rate": _safe_div(top1_cov, n),
            "real_top2_covered_by_pred_top2_rate": _safe_div(top2_cov, n),
            "real_top2_missing_rate": _safe_div(miss, n),
        }

        for src in sorted(total_by_source):
            by_layer_rows.append({
                "distance": d,
                "group_by": "source_layer",
                "layer": src,
                "num_tokens": total_by_source[src],
                "real_top2_missing_count": miss_by_source[src],
                "real_top2_missing_rate": _safe_div(miss_by_source[src], total_by_source[src]),
            })
        for tgt in sorted(total_by_target):
            by_layer_rows.append({
                "distance": d,
                "group_by": "target_layer",
                "layer": tgt,
                "num_tokens": total_by_target[tgt],
                "real_top2_missing_count": miss_by_target[tgt],
                "real_top2_missing_rate": _safe_div(miss_by_target[tgt], total_by_target[tgt]),
            })
        for exp in sorted(total_by_expert):
            by_expert_rows.append({
                "distance": d,
                "expert_id": exp,
                "num_tokens_where_real_top2_is_expert": total_by_expert[exp],
                "real_top2_missing_count": miss_by_expert[exp],
                "real_top2_missing_rate": _safe_div(miss_by_expert[exp], total_by_expert[exp]),
            })

    (out_dir / "real_top2_missing_summary.json").write_text(
        json.dumps(summary, ensure_ascii=True, indent=2) + "\n", encoding="utf-8"
    )
    _write_csv(
        out_dir / "real_top2_missing_by_layer.csv",
        by_layer_rows,
        ["distance", "group_by", "layer", "num_tokens", "real_top2_missing_count", "real_top2_missing_rate"],
    )
    _write_csv(
        out_dir / "real_top2_missing_by_expert.csv",
        by_expert_rows,
        ["distance", "expert_id", "num_tokens_where_real_top2_is_expert", "real_top2_missing_count", "real_top2_missing_rate"],
    )

    # 4) router confidence vs missing (currently unavailable in details)
    first = rows[0] if rows else {}
    has_future_probs = (
        "future_router_probs" in first
        or "future_router_probs_next1" in first
        or "future_router_probs_next2" in first
    )
    router_conf = {
        "available": has_future_probs,
        "reason": "details_jsonl has no future_router_probs fields; current dataset also lacks future_router_probs_next1/next2",
        "required_next_step": "re-run evaluation and save per-token future_router_probs in prefill_predictor_details.jsonl",
        "stats": None,
    }
    (out_dir / "router_confidence_vs_top2_missing.json").write_text(
        json.dumps(router_conf, ensure_ascii=True, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "router_confidence_vs_top2_missing.md").write_text(
        (
            "## Router Confidence vs Real Top2 Missing\n"
            "- available: false\n"
            "- reason: details.jsonl does not contain future_router_probs-related fields.\n"
            "- dataset status: current training dataset also has no future_router_probs_next1/next2.\n"
            "- action: regenerate details with per-token future router probabilities before running this section.\n"
        ),
        encoding="utf-8",
    )

    print(f"[Info] Loaded rows: {len(rows)}")
    print(f"[Info] Wrote outputs to: {out_dir}")


if __name__ == "__main__":
    main()
