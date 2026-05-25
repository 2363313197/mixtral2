#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--no-history-metrics", required=True)
    p.add_argument("--no-history-details", required=True)
    p.add_argument("--all-history-metrics", required=True)
    p.add_argument("--all-history-details", required=True)
    p.add_argument("--weighted-bce-13-metrics", required=True)
    p.add_argument("--weighted-bce-13-details", required=True)
    p.add_argument("--weighted-bce-15-metrics", required=True)
    p.add_argument("--weighted-bce-15-details", required=True)
    p.add_argument("--history-window-w4-metrics", required=True)
    p.add_argument("--history-window-w4-details", required=True)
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


def coverage_from_details(details_path: str):
    rows = [json.loads(x) for x in Path(details_path).read_text(encoding="utf-8").splitlines() if x.strip()]
    out = {}
    for dist in [1, 2]:
        rs = [r for r in rows if int(r["distance"]) == dist]
        n = len(rs)
        if n == 0:
            out[dist] = {
                "real_top1_covered_by_pred_top2_rate": 0.0,
                "real_top2_covered_by_pred_top2_rate": 0.0,
                "both_covered_rate": 0.0,
            }
            continue
        c1 = c2 = both = 0
        for r in rs:
            pred = set(r["pred_top2"])
            t1 = int(r["real_top2"][0]) in pred
            t2 = int(r["real_top2"][1]) in pred
            c1 += int(t1)
            c2 += int(t2)
            both += int(t1 and t2)
        out[dist] = {
            "real_top1_covered_by_pred_top2_rate": c1 / n,
            "real_top2_covered_by_pred_top2_rate": c2 / n,
            "both_covered_rate": both / n,
        }
    return out


def main():
    args = parse_args()
    model_inputs = {
        "no_history": (args.no_history_metrics, args.no_history_details),
        "all_history": (args.all_history_metrics, args.all_history_details),
        "weighted_bce_13": (args.weighted_bce_13_metrics, args.weighted_bce_13_details),
        "weighted_bce_15": (args.weighted_bce_15_metrics, args.weighted_bce_15_details),
        "history_window_w4": (args.history_window_w4_metrics, args.history_window_w4_details),
    }

    rows = []
    for model, (m_path, d_path) in model_inputs.items():
        m = json.loads(Path(m_path).read_text(encoding="utf-8"))
        cov = coverage_from_details(d_path)
        for dist, dkey in [(1, "distance_1"), (2, "distance_2")]:
            row = {
                "model": model,
                "distance": dist,
                "top1_exact_acc": float(_get(m, [dkey, "top1_exact_acc"], 0.0)),
                "top2_set_acc": float(_get(m, [dkey, "top2_set_acc"], 0.0)),
                "top2_hit_rate": float(_get(m, [dkey, "top2_hit_rate"], 0.0)),
                "any_hit_rate": float(_get(m, [dkey, "any_hit_rate"], 0.0)),
                "real_top1_covered_by_pred_top2_rate": cov[dist]["real_top1_covered_by_pred_top2_rate"],
                "real_top2_covered_by_pred_top2_rate": cov[dist]["real_top2_covered_by_pred_top2_rate"],
                "both_covered_rate": cov[dist]["both_covered_rate"],
                "selected_top2_hit_rate@0.5": float(_get(m, [dkey, "confidence_thresholds", "0.5", "selected_top2_hit_rate"], 0.0)),
                "selected_top2_hit_rate@0.7": float(_get(m, [dkey, "confidence_thresholds", "0.7", "selected_top2_hit_rate"], 0.0)),
            }
            rows.append(row)

    out = {"rows": rows}
    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")

    cols = [
        "model", "distance", "top1_exact_acc", "top2_set_acc", "top2_hit_rate", "any_hit_rate",
        "real_top1_covered_by_pred_top2_rate", "real_top2_covered_by_pred_top2_rate", "both_covered_rate",
        "selected_top2_hit_rate@0.5", "selected_top2_hit_rate@0.7"
    ]

    with Path(args.output_csv).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    lines = ["# Decode Accuracy Enhancement Compare", ""]
    for dist in [1, 2]:
        lines.append(f"## distance={dist}")
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "|".join(["---"] * len(cols)) + "|")
        for r in [x for x in rows if x["distance"] == dist]:
            vals = []
            for c in cols:
                v = r[c]
                if isinstance(v, float):
                    vals.append(f"{v:.6f}")
                else:
                    vals.append(str(v))
            lines.append("| " + " | ".join(vals) + " |")
        lines.append("")
    Path(args.output_md).write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[Info] wrote: {args.output_json}")
    print(f"[Info] wrote: {args.output_md}")
    print(f"[Info] wrote: {args.output_csv}")


if __name__ == "__main__":
    main()
