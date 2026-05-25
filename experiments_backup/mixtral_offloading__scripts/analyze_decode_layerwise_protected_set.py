#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze decode layer-wise protected_set / prefetch candidates")
    p.add_argument(
        "--details-jsonl",
        default="/root/autodl-tmp/eval_decode_predictor_bce/decode_predictor_details.jsonl",
    )
    p.add_argument(
        "--output-dir",
        default="/root/autodl-tmp/eval_decode_predictor_bce",
    )
    return p.parse_args()


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def _bucket(conf: float) -> str:
    if conf >= 0.7:
        return "high"
    if conf >= 0.5:
        return "mid"
    return "low"


def _aggregate_layerwise(rows: List[Dict]) -> Dict[Tuple[int, int], Dict]:
    # key: (decode_step_idx, target_layer)
    out: Dict[Tuple[int, int], Dict] = {}
    for r in rows:
        step = int(r["decode_step_idx"])
        layer = int(r["target_layer"])
        key = (step, layer)
        if key not in out:
            out[key] = {
                "decode_step_idx": step,
                "target_layer": layer,
                "protected_set": set(),
                "prefetch_candidate_set": set(),
                "real_set": set(),
                "distance_counts": {1: 0, 2: 0},
            }

        conf = float(r["confidence_sum_top2"])
        b = _bucket(conf)
        pred = [int(r["pred_top2"][0]), int(r["pred_top2"][1])]
        real = [int(r["real_top2"][0]), int(r["real_top2"][1])]
        d = int(r["distance"])
        if d in (1, 2):
            out[key]["distance_counts"][d] += 1

        # strategy
        if b in {"high", "mid"}:
            out[key]["protected_set"].update(pred)
        if b == "high":
            out[key]["prefetch_candidate_set"].update(pred)
        out[key]["real_set"].update(real)
    return out


def _metrics_for_entries(entries: List[Dict]) -> Dict:
    n = len(entries)
    if n == 0:
        return {
            "num_layer_steps": 0,
            "avg_protected_set_size_per_layer_step": 0.0,
            "avg_prefetch_candidate_size_per_layer_step": 0.0,
            "protected_set_hit_rate": 0.0,
            "protected_set_top2_coverage": 0.0,
            "prefetch_candidate_hit_rate": 0.0,
            "prefetch_candidate_top2_coverage": 0.0,
            "empty_protected_set_ratio": 0.0,
            "empty_prefetch_candidate_ratio": 0.0,
        }

    prot_size = pref_size = 0.0
    prot_hit = pref_hit = 0.0
    prot_cov = pref_cov = 0.0
    empty_prot = empty_pref = 0
    for e in entries:
        prot = e["protected_set"]
        pref = e["prefetch_candidate_set"]
        real = e["real_set"]
        prot_size += len(prot)
        pref_size += len(pref)
        if len(prot) == 0:
            empty_prot += 1
        if len(pref) == 0:
            empty_pref += 1

        inter_prot = len(real & prot)
        inter_pref = len(real & pref)
        prot_hit += 1.0 if inter_prot > 0 else 0.0
        pref_hit += 1.0 if inter_pref > 0 else 0.0
        prot_cov += _safe_div(inter_prot, max(len(real), 1))
        pref_cov += _safe_div(inter_pref, max(len(real), 1))

    return {
        "num_layer_steps": n,
        "avg_protected_set_size_per_layer_step": _safe_div(prot_size, n),
        "avg_prefetch_candidate_size_per_layer_step": _safe_div(pref_size, n),
        "protected_set_hit_rate": _safe_div(prot_hit, n),
        "protected_set_top2_coverage": _safe_div(prot_cov, n),
        "prefetch_candidate_hit_rate": _safe_div(pref_hit, n),
        "prefetch_candidate_top2_coverage": _safe_div(pref_cov, n),
        "empty_protected_set_ratio": _safe_div(empty_prot, n),
        "empty_prefetch_candidate_ratio": _safe_div(empty_pref, n),
    }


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

    layer_steps = _aggregate_layerwise(rows)
    entries = list(layer_steps.values())

    overall = _metrics_for_entries(entries)

    # by target layer
    by_layer: Dict[int, List[Dict]] = defaultdict(list)
    for e in entries:
        by_layer[int(e["target_layer"])].append(e)
    by_layer_rows = []
    by_layer_json = {}
    for layer in sorted(by_layer.keys()):
        m = _metrics_for_entries(by_layer[layer])
        row = {"target_layer": layer, **m}
        by_layer_rows.append(row)
        by_layer_json[str(layer)] = m

    # by dominant distance per (step, layer)
    d1_entries = []
    d2_entries = []
    for e in entries:
        if e["distance_counts"][1] >= e["distance_counts"][2]:
            d1_entries.append(e)
        if e["distance_counts"][2] >= e["distance_counts"][1]:
            d2_entries.append(e)
    by_distance = {
        "distance_1": _metrics_for_entries(d1_entries),
        "distance_2": _metrics_for_entries(d2_entries),
    }

    # step-level union baseline for comparison
    step_union: Dict[int, Dict] = {}
    for e in entries:
        s = int(e["decode_step_idx"])
        if s not in step_union:
            step_union[s] = {"protected_set": set(), "prefetch_set": set(), "real_set": set()}
        step_union[s]["protected_set"].update(e["protected_set"])
        step_union[s]["prefetch_set"].update(e["prefetch_candidate_set"])
        step_union[s]["real_set"].update(e["real_set"])

    su_n = len(step_union)
    su_avg_prot = _safe_div(sum(len(v["protected_set"]) for v in step_union.values()), su_n)
    su_avg_pref = _safe_div(sum(len(v["prefetch_set"]) for v in step_union.values()), su_n)

    analysis = {
        "num_rows": len(rows),
        "num_layer_steps": len(entries),
        "overall_layerwise": overall,
        "by_distance": by_distance,
        "step_level_union_baseline": {
            "num_steps": su_n,
            "avg_protected_set_size_per_step": su_avg_prot,
            "avg_prefetch_candidate_size_per_step": su_avg_pref,
        },
        "comparison": {
            "step_union_avg_size_is_8_like_and_overwide": su_avg_prot >= 7.5,
            "layerwise_avg_size_reduction": su_avg_prot - overall["avg_protected_set_size_per_layer_step"],
        },
    }

    # outputs
    (out_dir / "decode_layerwise_protected_set_analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=True, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "decode_layerwise_protected_set_by_layer.json").write_text(
        json.dumps(by_layer_json, ensure_ascii=True, indent=2) + "\n", encoding="utf-8"
    )

    with (out_dir / "decode_layerwise_protected_set_by_layer.csv").open("w", encoding="utf-8", newline="") as f:
        fields = [
            "target_layer",
            "num_layer_steps",
            "avg_protected_set_size_per_layer_step",
            "avg_prefetch_candidate_size_per_layer_step",
            "protected_set_hit_rate",
            "protected_set_top2_coverage",
            "prefetch_candidate_hit_rate",
            "prefetch_candidate_top2_coverage",
            "empty_protected_set_ratio",
            "empty_prefetch_candidate_ratio",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in by_layer_rows:
            w.writerow(r)

    md = [
        "# Decode Layer-wise Protected Set Analysis",
        "",
        "## Overall layer-wise",
        f"- avg_protected_set_size_per_layer_step: {overall['avg_protected_set_size_per_layer_step']:.6f}",
        f"- avg_prefetch_candidate_size_per_layer_step: {overall['avg_prefetch_candidate_size_per_layer_step']:.6f}",
        f"- protected_set_hit_rate: {overall['protected_set_hit_rate']:.6f}",
        f"- protected_set_top2_coverage: {overall['protected_set_top2_coverage']:.6f}",
        f"- prefetch_candidate_hit_rate: {overall['prefetch_candidate_hit_rate']:.6f}",
        f"- prefetch_candidate_top2_coverage: {overall['prefetch_candidate_top2_coverage']:.6f}",
        f"- empty_protected_set_ratio: {overall['empty_protected_set_ratio']:.6f}",
        f"- empty_prefetch_candidate_ratio: {overall['empty_prefetch_candidate_ratio']:.6f}",
        "",
        "## By distance",
        f"- distance=1 avg_protected_set_size_per_layer_step: {by_distance['distance_1']['avg_protected_set_size_per_layer_step']:.6f}",
        f"- distance=1 avg_prefetch_candidate_size_per_layer_step: {by_distance['distance_1']['avg_prefetch_candidate_size_per_layer_step']:.6f}",
        f"- distance=1 protected_set_hit_rate: {by_distance['distance_1']['protected_set_hit_rate']:.6f}",
        f"- distance=1 prefetch_candidate_hit_rate: {by_distance['distance_1']['prefetch_candidate_hit_rate']:.6f}",
        f"- distance=2 avg_protected_set_size_per_layer_step: {by_distance['distance_2']['avg_protected_set_size_per_layer_step']:.6f}",
        f"- distance=2 avg_prefetch_candidate_size_per_layer_step: {by_distance['distance_2']['avg_prefetch_candidate_size_per_layer_step']:.6f}",
        f"- distance=2 protected_set_hit_rate: {by_distance['distance_2']['protected_set_hit_rate']:.6f}",
        f"- distance=2 prefetch_candidate_hit_rate: {by_distance['distance_2']['prefetch_candidate_hit_rate']:.6f}",
        "",
        "## Step-level Union vs Layer-wise",
        f"- step_level_union avg_protected_set_size_per_step: {su_avg_prot:.6f}",
        f"- step_level_union avg_prefetch_candidate_size_per_step: {su_avg_pref:.6f}",
        f"- layerwise avg_protected_set_size_per_layer_step: {overall['avg_protected_set_size_per_layer_step']:.6f}",
        f"- layerwise avg_prefetch_candidate_size_per_layer_step: {overall['avg_prefetch_candidate_size_per_layer_step']:.6f}",
        f"- layerwise size reduction (protected): {su_avg_prot - overall['avg_protected_set_size_per_layer_step']:.6f}",
    ]
    (out_dir / "decode_layerwise_protected_set_analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"[Info] Loaded rows: {len(rows)}")
    print(f"[Info] Layer-wise keys: {len(entries)}")
    print(f"[Info] Wrote: {out_dir / 'decode_layerwise_protected_set_analysis.json'}")
    print(f"[Info] Wrote: {out_dir / 'decode_layerwise_protected_set_analysis.md'}")
    print(f"[Info] Wrote: {out_dir / 'decode_layerwise_protected_set_by_layer.csv'}")
    print(f"[Info] Wrote: {out_dir / 'decode_layerwise_protected_set_by_layer.json'}")


if __name__ == "__main__":
    main()
