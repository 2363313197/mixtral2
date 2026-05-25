#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze relation between real top2 missing and router probability signals")
    p.add_argument(
        "--details-jsonl",
        default="/root/autodl-tmp/eval_bce_with_future_router_probs/prefill_predictor_details.jsonl",
    )
    p.add_argument(
        "--output-dir",
        default="/root/autodl-tmp/router_prob_vs_top2_missing",
    )
    p.add_argument("--focus-source-layer", type=int, default=30)
    p.add_argument("--focus-target-layer", type=int, default=31)
    return p.parse_args()


def _safe_div(a: float, b: int) -> float:
    return float(a) / float(b) if b > 0 else 0.0


def _bucket_prob(v: float) -> str:
    if v < 0.1:
        return "0.0-0.1"
    if v < 0.2:
        return "0.1-0.2"
    if v < 0.3:
        return "0.2-0.3"
    if v < 0.4:
        return "0.3-0.4"
    return "0.4+"


def _bucket_gap(v: float) -> str:
    if v <= 0.01:
        return "<=0.01"
    if v <= 0.03:
        return "0.01-0.03"
    if v <= 0.05:
        return "0.03-0.05"
    if v <= 0.1:
        return "0.05-0.1"
    return ">0.1"


def _init_acc() -> Dict:
    return {"num_tokens": 0, "covered": 0, "missing": 0, "conf_sum": 0.0}


def _finalize_acc(acc: Dict) -> Dict:
    n = acc["num_tokens"]
    return {
        "num_tokens": n,
        "real_top2_covered_rate": _safe_div(acc["covered"], n),
        "real_top2_missing_rate": _safe_div(acc["missing"], n),
        "avg_confidence_sum_top2": _safe_div(acc["conf_sum"], n),
    }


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

    by_distance = {1: [], 2: []}
    for r in rows:
        d = int(r["distance"])
        if d in by_distance:
            by_distance[d].append(r)

    # 1) hit vs miss stats
    summary: Dict[str, Dict] = {}
    prob_bucket_rows: List[Dict] = []
    gap_bucket_rows: List[Dict] = []
    layer30_summary: Dict[str, Dict] = {}

    prob_bucket_order = ["0.0-0.1", "0.1-0.2", "0.2-0.3", "0.3-0.4", "0.4+"]
    gap_bucket_order = ["<=0.01", "0.01-0.03", "0.03-0.05", "0.05-0.1", ">0.1"]

    for d in [1, 2]:
        drows = by_distance[d]
        hit_probs, miss_probs = [], []
        hit_gaps, miss_gaps = [], []
        prob_buckets = defaultdict(_init_acc)
        gap_buckets = defaultdict(_init_acc)

        focus_rows = []
        other_rows = []
        for r in drows:
            src = int(r["source_layer"])
            tgt = int(r["target_layer"])
            pred = r["pred_top2"]
            real2 = int(r["real_top2"][1])
            covered = real2 in pred
            p2 = float(r["real_top2_prob"])
            g23 = float(r["real_top2_top3_gap"])
            conf_sum = float(r.get("confidence_sum_top2", 0.0))

            if covered:
                hit_probs.append(p2)
                hit_gaps.append(g23)
            else:
                miss_probs.append(p2)
                miss_gaps.append(g23)

            pb = _bucket_prob(p2)
            gb = _bucket_gap(g23)
            for acc in [prob_buckets[pb], gap_buckets[gb]]:
                acc["num_tokens"] += 1
                acc["covered"] += int(covered)
                acc["missing"] += int(not covered)
                acc["conf_sum"] += conf_sum

            if src == args.focus_source_layer and tgt == args.focus_target_layer:
                focus_rows.append((p2, g23, covered))
            else:
                other_rows.append((p2, g23, covered))

        summary[f"distance_{d}"] = {
            "num_tokens": len(drows),
            "hit_real_top2_avg_prob": _safe_div(sum(hit_probs), len(hit_probs)),
            "miss_real_top2_avg_prob": _safe_div(sum(miss_probs), len(miss_probs)),
            "hit_real_top2_avg_top2_top3_gap": _safe_div(sum(hit_gaps), len(hit_gaps)),
            "miss_real_top2_avg_top2_top3_gap": _safe_div(sum(miss_gaps), len(miss_gaps)),
            "hit_num_tokens": len(hit_probs),
            "miss_num_tokens": len(miss_probs),
        }

        for b in prob_bucket_order:
            acc = _finalize_acc(prob_buckets[b])
            prob_bucket_rows.append({"distance": d, "bucket": b, **acc})

        for b in gap_bucket_order:
            acc = _finalize_acc(gap_buckets[b])
            gap_bucket_rows.append({"distance": d, "bucket": b, **acc})

        def _agg(tuples: List[Tuple[float, float, bool]]) -> Dict:
            n = len(tuples)
            return {
                "num_tokens": n,
                "real_top2_avg_prob": _safe_div(sum(x[0] for x in tuples), n),
                "real_top2_top3_gap": _safe_div(sum(x[1] for x in tuples), n),
                "real_top2_covered_rate": _safe_div(sum(1 for x in tuples if x[2]), n),
            }

        focus = _agg(focus_rows)
        other = _agg(other_rows)
        layer30_summary[f"distance_{d}"] = {
            "focus_layer_pair": {
                "source_layer": args.focus_source_layer,
                "target_layer": args.focus_target_layer,
            },
            "focus": focus,
            "others": other,
            "delta_focus_minus_others": {
                "real_top2_avg_prob": focus["real_top2_avg_prob"] - other["real_top2_avg_prob"],
                "real_top2_top3_gap": focus["real_top2_top3_gap"] - other["real_top2_top3_gap"],
                "real_top2_covered_rate": focus["real_top2_covered_rate"] - other["real_top2_covered_rate"],
            },
        }

    (out_dir / "router_prob_vs_top2_missing.json").write_text(
        json.dumps(summary, ensure_ascii=True, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "layer30_router_prob_analysis.json").write_text(
        json.dumps(layer30_summary, ensure_ascii=True, indent=2) + "\n", encoding="utf-8"
    )

    _write_csv(
        out_dir / "real_top2_prob_bucket.csv",
        prob_bucket_rows,
        ["distance", "bucket", "num_tokens", "real_top2_covered_rate", "real_top2_missing_rate", "avg_confidence_sum_top2"],
    )
    _write_csv(
        out_dir / "top2_top3_gap_bucket.csv",
        gap_bucket_rows,
        ["distance", "bucket", "num_tokens", "real_top2_covered_rate", "real_top2_missing_rate", "avg_confidence_sum_top2"],
    )

    md = []
    for d in [1, 2]:
        x = summary[f"distance_{d}"]
        md.append(f"## distance={d}")
        md.append(f"- hit_real_top2_avg_prob: {x['hit_real_top2_avg_prob']:.6f}")
        md.append(f"- miss_real_top2_avg_prob: {x['miss_real_top2_avg_prob']:.6f}")
        md.append(f"- hit_real_top2_avg_top2_top3_gap: {x['hit_real_top2_avg_top2_top3_gap']:.6f}")
        md.append(f"- miss_real_top2_avg_top2_top3_gap: {x['miss_real_top2_avg_top2_top3_gap']:.6f}")
        md.append("")
    (out_dir / "router_prob_vs_top2_missing.md").write_text("\n".join(md).strip() + "\n", encoding="utf-8")

    md2 = []
    for d in [1, 2]:
        x = layer30_summary[f"distance_{d}"]
        md2.append(f"## distance={d}")
        md2.append(f"- focus_real_top2_avg_prob: {x['focus']['real_top2_avg_prob']:.6f}")
        md2.append(f"- others_real_top2_avg_prob: {x['others']['real_top2_avg_prob']:.6f}")
        md2.append(f"- focus_real_top2_top3_gap: {x['focus']['real_top2_top3_gap']:.6f}")
        md2.append(f"- others_real_top2_top3_gap: {x['others']['real_top2_top3_gap']:.6f}")
        md2.append(f"- focus_real_top2_covered_rate: {x['focus']['real_top2_covered_rate']:.6f}")
        md2.append(f"- others_real_top2_covered_rate: {x['others']['real_top2_covered_rate']:.6f}")
        md2.append("")
    (out_dir / "layer30_router_prob_analysis.md").write_text("\n".join(md2).strip() + "\n", encoding="utf-8")

    print(f"[Info] Loaded rows: {len(rows)}")
    print(f"[Info] Wrote outputs to: {out_dir}")


if __name__ == "__main__":
    main()
