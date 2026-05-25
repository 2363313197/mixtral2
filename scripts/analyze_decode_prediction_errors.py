#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--details-jsonl", default="/root/autodl-tmp/eval_decode_history/decode_predictor_details.jsonl")
    p.add_argument("--output-dir", default="/root/autodl-tmp/decode_prediction_error_analysis")
    return p.parse_args()


def load_rows(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def cov_flags(r):
    pred = set(r["pred_top2"])
    real1 = int(r["real_top2"][0])
    real2 = int(r["real_top2"][1])
    c1 = real1 in pred
    c2 = real2 in pred
    return c1, c2


def metrics_from_rows(rows):
    n = len(rows)
    if n == 0:
        return {
            "top1_exact_acc": 0.0,
            "top2_set_acc": 0.0,
            "top2_hit_rate": 0.0,
            "any_hit_rate": 0.0,
            "real_top1_covered_by_pred_top2_rate": 0.0,
            "real_top2_covered_by_pred_top2_rate": 0.0,
            "both_covered_rate": 0.0,
            "only_real_top1_covered_rate": 0.0,
            "only_real_top2_covered_rate": 0.0,
            "neither_covered_rate": 0.0,
            "num_tokens": 0,
        }
    top1_exact = 0
    top2_set = 0
    top2_hit_sum = 0.0
    any_hit = 0
    c1_sum = c2_sum = both = only1 = only2 = neither = 0
    for r in rows:
        pred = r["pred_top2"]
        real = r["real_top2"]
        pset = set(pred)
        rset = set(real)
        top1_exact += int(pred[0] == real[0])
        top2_set += int(pset == rset)
        hit = int(real[0] in pset) + int(real[1] in pset)
        top2_hit_sum += hit / 2.0
        any_hit += int(hit > 0)
        c1, c2 = cov_flags(r)
        c1_sum += int(c1)
        c2_sum += int(c2)
        both += int(c1 and c2)
        only1 += int(c1 and not c2)
        only2 += int(c2 and not c1)
        neither += int((not c1) and (not c2))
    return {
        "top1_exact_acc": top1_exact / n,
        "top2_set_acc": top2_set / n,
        "top2_hit_rate": top2_hit_sum / n,
        "any_hit_rate": any_hit / n,
        "real_top1_covered_by_pred_top2_rate": c1_sum / n,
        "real_top2_covered_by_pred_top2_rate": c2_sum / n,
        "both_covered_rate": both / n,
        "only_real_top1_covered_rate": only1 / n,
        "only_real_top2_covered_rate": only2 / n,
        "neither_covered_rate": neither / n,
        "num_tokens": n,
    }


def main():
    args = parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(Path(args.details_jsonl))

    by_dist = defaultdict(list)
    by_layer = defaultdict(list)
    by_step_bucket = defaultdict(list)
    for r in rows:
        d = int(r["distance"])
        by_dist[d].append(r)
        by_layer[(d, int(r["source_layer"]), int(r["target_layer"]))].append(r)
        step = int(r.get("decode_step_idx", 0))
        if step <= 7:
            b = "0-7"
        elif step <= 15:
            b = "8-15"
        elif step <= 31:
            b = "16-31"
        else:
            b = "32-63"
        by_step_bucket[(d, b)].append(r)

    summary = {
        "distance_1": metrics_from_rows(by_dist[1]),
        "distance_2": metrics_from_rows(by_dist[2]),
    }

    layer_rows = []
    for (d, sl, tl), rs in sorted(by_layer.items()):
        m = metrics_from_rows(rs)
        layer_rows.append({"distance": d, "source_layer": sl, "target_layer": tl, **m})

    step_rows = []
    for (d, b), rs in sorted(by_step_bucket.items(), key=lambda x: (x[0][0], x[0][1])):
        m = metrics_from_rows(rs)
        step_rows.append({
            "distance": d,
            "decode_step_bucket": b,
            "top2_hit_rate": m["top2_hit_rate"],
            "any_hit_rate": m["any_hit_rate"],
            "real_top1_coverage": m["real_top1_covered_by_pred_top2_rate"],
            "real_top2_coverage": m["real_top2_covered_by_pred_top2_rate"],
            "num_tokens": m["num_tokens"],
        })

    has_real_probs = any("real_top2_top3_gap" in r for r in rows)
    margin_rows = []
    if has_real_probs:
        bins = [(-1e9, 0.01, "<=0.01"), (0.01, 0.03, "(0.01,0.03]"), (0.03, 0.05, "(0.03,0.05]"), (0.05, 1e9, ">0.05")]
        grouped = defaultdict(list)
        for r in rows:
            gap = float(r.get("real_top2_top3_gap", 0.0))
            miss = int(int(r["real_top2"][1]) not in set(r["pred_top2"]))
            for lo, hi, name in bins:
                if lo < gap <= hi:
                    grouped[name].append((gap, miss, float(r.get("real_top2_prob", 0.0)), float(r.get("real_top3_prob", 0.0))))
                    break
        for name, vals in grouped.items():
            n = len(vals)
            margin_rows.append({
                "gap_bucket": name,
                "num_tokens": n,
                "top2_missing_rate": sum(v[1] for v in vals) / n if n else 0.0,
                "avg_real_top2_prob": mean(v[2] for v in vals) if n else 0.0,
                "avg_real_top3_prob": mean(v[3] for v in vals) if n else 0.0,
                "avg_gap": mean(v[0] for v in vals) if n else 0.0,
            })

    worst5 = sorted(layer_rows, key=lambda x: x["top2_hit_rate"])[:5]
    summary["worst5_layers_by_top2_hit_rate"] = worst5

    (outdir / "decode_error_summary.json").write_text(json.dumps(summary, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")

    with (outdir / "decode_per_layer_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["distance", "source_layer", "target_layer", "top1_exact_acc", "top2_set_acc", "top2_hit_rate", "any_hit_rate", "real_top1_covered_by_pred_top2_rate", "real_top2_covered_by_pred_top2_rate", "both_covered_rate", "only_real_top1_covered_rate", "only_real_top2_covered_rate", "neither_covered_rate", "num_tokens"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in layer_rows:
            w.writerow(r)

    with (outdir / "decode_step_bucket_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["distance", "decode_step_bucket", "top2_hit_rate", "any_hit_rate", "real_top1_coverage", "real_top2_coverage", "num_tokens"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in step_rows:
            w.writerow(r)

    with (outdir / "decode_router_margin_analysis.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["gap_bucket", "num_tokens", "top2_missing_rate", "avg_real_top2_prob", "avg_real_top3_prob", "avg_gap"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in margin_rows:
            w.writerow(r)

    md = ["# Decode Error Summary", ""]
    for dk in ["distance_1", "distance_2"]:
        m = summary[dk]
        md.append(f"## {dk}")
        for k in ["top2_hit_rate", "any_hit_rate", "real_top1_covered_by_pred_top2_rate", "real_top2_covered_by_pred_top2_rate", "both_covered_rate", "only_real_top1_covered_rate", "only_real_top2_covered_rate", "neither_covered_rate", "num_tokens"]:
            md.append(f"- {k}: {m[k]:.6f}" if isinstance(m[k], float) else f"- {k}: {m[k]}")
        md.append("")
    md.append("## worst5_layers_by_top2_hit_rate")
    for r in worst5:
        md.append(f"- distance={r['distance']} source={r['source_layer']} target={r['target_layer']} top2_hit_rate={r['top2_hit_rate']:.6f} real_top2_coverage={r['real_top2_covered_by_pred_top2_rate']:.6f}")
    (outdir / "decode_error_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"[Info] wrote: {outdir / 'decode_error_summary.json'}")
    print(f"[Info] wrote: {outdir / 'decode_error_summary.md'}")
    print(f"[Info] wrote: {outdir / 'decode_per_layer_metrics.csv'}")
    print(f"[Info] wrote: {outdir / 'decode_step_bucket_metrics.csv'}")
    print(f"[Info] wrote: {outdir / 'decode_router_margin_analysis.csv'}")


if __name__ == "__main__":
    main()
