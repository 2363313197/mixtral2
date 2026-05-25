#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--no-history", required=True)
    p.add_argument("--prev-router-only", required=True)
    p.add_argument("--prev-top2-only", required=True)
    p.add_argument("--recent-usage-only", required=True)
    p.add_argument("--all-history", required=True)
    p.add_argument("--output-json", required=True)
    p.add_argument("--output-md", required=True)
    p.add_argument("--output-csv", required=True)
    return p.parse_args()


def _get(d, path, default=0.0):
    cur = d
    for k in path:
        if k not in cur:
            return default
        cur = cur[k]
    return cur


def _pct_impr(base: float, cur: float) -> float:
    if base == 0:
        return 0.0
    return (cur - base) / base * 100.0


def _extract_row(metrics: dict, distance_key: str, model: str) -> dict:
    return {
        "model": model,
        "distance": 1 if distance_key == "distance_1" else 2,
        "top1_exact_acc": float(_get(metrics, [distance_key, "top1_exact_acc"], 0.0)),
        "top2_set_acc": float(_get(metrics, [distance_key, "top2_set_acc"], 0.0)),
        "top2_hit_rate": float(_get(metrics, [distance_key, "top2_hit_rate"], 0.0)),
        "any_hit_rate": float(_get(metrics, [distance_key, "any_hit_rate"], 0.0)),
        "confidence_0.5_coverage": float(
            _get(metrics, [distance_key, "confidence_thresholds", "0.5", "coverage_ratio"], 0.0)
        ),
        "confidence_0.5_selected_top2_hit_rate": float(
            _get(metrics, [distance_key, "confidence_thresholds", "0.5", "selected_top2_hit_rate"], 0.0)
        ),
        "confidence_0.5_selected_any_hit_rate": float(
            _get(metrics, [distance_key, "confidence_thresholds", "0.5", "selected_any_hit_rate"], 0.0)
        ),
        "confidence_0.7_coverage": float(
            _get(metrics, [distance_key, "confidence_thresholds", "0.7", "coverage_ratio"], 0.0)
        ),
        "confidence_0.7_selected_top2_hit_rate": float(
            _get(metrics, [distance_key, "confidence_thresholds", "0.7", "selected_top2_hit_rate"], 0.0)
        ),
        "confidence_0.7_selected_any_hit_rate": float(
            _get(metrics, [distance_key, "confidence_thresholds", "0.7", "selected_any_hit_rate"], 0.0)
        ),
    }


def main():
    args = parse_args()

    model_to_path = {
        "no_history": args.no_history,
        "prev_router_only": args.prev_router_only,
        "prev_top2_only": args.prev_top2_only,
        "recent_usage_only": args.recent_usage_only,
        "all_history": args.all_history,
    }
    model_to_metrics = {k: json.loads(Path(v).read_text(encoding="utf-8")) for k, v in model_to_path.items()}

    rows = []
    for model in ["no_history", "prev_router_only", "prev_top2_only", "recent_usage_only", "all_history"]:
        for distance_key in ["distance_1", "distance_2"]:
            rows.append(_extract_row(model_to_metrics[model], distance_key, model))

    baseline_by_distance = {
        1: next(r for r in rows if r["model"] == "no_history" and r["distance"] == 1),
        2: next(r for r in rows if r["model"] == "no_history" and r["distance"] == 2),
    }
    for r in rows:
        b = baseline_by_distance[r["distance"]]
        r["vs_no_history_top2_hit_rate_abs"] = r["top2_hit_rate"] - b["top2_hit_rate"]
        r["vs_no_history_top2_hit_rate_pct"] = _pct_impr(b["top2_hit_rate"], r["top2_hit_rate"])
        r["vs_no_history_any_hit_rate_abs"] = r["any_hit_rate"] - b["any_hit_rate"]
        r["vs_no_history_any_hit_rate_pct"] = _pct_impr(b["any_hit_rate"], r["any_hit_rate"])
        r["vs_no_history_conf_0.5_selected_top2_hit_rate_abs"] = (
            r["confidence_0.5_selected_top2_hit_rate"] - b["confidence_0.5_selected_top2_hit_rate"]
        )
        r["vs_no_history_conf_0.5_selected_top2_hit_rate_pct"] = _pct_impr(
            b["confidence_0.5_selected_top2_hit_rate"], r["confidence_0.5_selected_top2_hit_rate"]
        )
        r["vs_no_history_conf_0.7_selected_top2_hit_rate_abs"] = (
            r["confidence_0.7_selected_top2_hit_rate"] - b["confidence_0.7_selected_top2_hit_rate"]
        )
        r["vs_no_history_conf_0.7_selected_top2_hit_rate_pct"] = _pct_impr(
            b["confidence_0.7_selected_top2_hit_rate"], r["confidence_0.7_selected_top2_hit_rate"]
        )

    out = {"models": model_to_path, "rows": rows}
    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")

    table_fields = [
        "model",
        "distance",
        "top1_exact_acc",
        "top2_set_acc",
        "top2_hit_rate",
        "any_hit_rate",
        "confidence_0.5_coverage",
        "confidence_0.5_selected_top2_hit_rate",
        "confidence_0.5_selected_any_hit_rate",
        "confidence_0.7_coverage",
        "confidence_0.7_selected_top2_hit_rate",
        "confidence_0.7_selected_any_hit_rate",
    ]
    extra_fields = [
        "vs_no_history_top2_hit_rate_abs",
        "vs_no_history_top2_hit_rate_pct",
        "vs_no_history_any_hit_rate_abs",
        "vs_no_history_any_hit_rate_pct",
        "vs_no_history_conf_0.5_selected_top2_hit_rate_abs",
        "vs_no_history_conf_0.5_selected_top2_hit_rate_pct",
        "vs_no_history_conf_0.7_selected_top2_hit_rate_abs",
        "vs_no_history_conf_0.7_selected_top2_hit_rate_pct",
    ]

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table_fields + extra_fields)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    lines = ["# Decode History Ablation Comparison", ""]
    for distance in [1, 2]:
        dist_rows = [r for r in rows if r["distance"] == distance]
        lines.append(f"## distance={distance}")
        lines.append("| " + " | ".join(table_fields + extra_fields) + " |")
        lines.append("|" + "|".join(["---"] * (len(table_fields) + len(extra_fields))) + "|")
        for r in dist_rows:
            vals = []
            for key in table_fields + extra_fields:
                val = r[key]
                if isinstance(val, float):
                    vals.append(f"{val:.6f}")
                else:
                    vals.append(str(val))
            lines.append("| " + " | ".join(vals) + " |")
        lines.append("")
    Path(args.output_md).write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[Info] wrote: {args.output_json}")
    print(f"[Info] wrote: {args.output_md}")
    print(f"[Info] wrote: {args.output_csv}")


if __name__ == "__main__":
    main()
