#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze decode protected_set / high-confidence prefetch policy")
    p.add_argument("--details-jsonl", default="/root/autodl-tmp/eval_decode_predictor_bce/decode_predictor_details.jsonl")
    p.add_argument("--output-dir", default="/root/autodl-tmp/eval_decode_predictor_bce")
    return p.parse_args()


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def _bucket(conf: float) -> str:
    if conf >= 0.7:
        return "high"
    if conf >= 0.5:
        return "mid"
    return "low"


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

    stats = {
        "high": {"n": 0, "top2_hit": 0.0, "any_hit": 0.0},
        "mid": {"n": 0, "top2_hit": 0.0, "any_hit": 0.0},
        "low": {"n": 0, "top2_hit": 0.0, "any_hit": 0.0},
    }
    per_step_protected: Dict[Tuple[str, int], set] = defaultdict(set)
    per_step_prefetch: Dict[Tuple[str, int], set] = defaultdict(set)
    per_step_real: Dict[Tuple[str, int], set] = defaultdict(set)

    for r in rows:
        conf = float(r["confidence_sum_top2"])
        b = _bucket(conf)
        pred = [int(r["pred_top2"][0]), int(r["pred_top2"][1])]
        real = [int(r["real_top2"][0]), int(r["real_top2"][1])]
        hits = int(real[0] in pred) + int(real[1] in pred)
        stats[b]["n"] += 1
        stats[b]["top2_hit"] += 0.5 * hits
        stats[b]["any_hit"] += 1.0 if hits > 0 else 0.0

        step = (str(r["prompt_id"]), int(r["decode_step_idx"]))
        # protected_set: high + mid
        if b in {"high", "mid"}:
            per_step_protected[step].update(pred)
        # prefetch candidates: high only
        if b == "high":
            per_step_prefetch[step].update(pred)
        per_step_real[step].update(real)

    total = len(rows)
    out = {}
    for b in ["high", "mid", "low"]:
        n = stats[b]["n"]
        out[f"{b}_coverage_ratio"] = _safe_div(n, total)
        out[f"{b}_top2_hit_rate"] = _safe_div(stats[b]["top2_hit"], n)
        out[f"{b}_any_hit_rate"] = _safe_div(stats[b]["any_hit"], n)

    step_keys = sorted(set(per_step_real.keys()) | set(per_step_protected.keys()) | set(per_step_prefetch.keys()))
    protected_sizes = []
    protected_hit = 0.0
    prefetch_sizes = []
    prefetch_hit = 0.0
    for sk in step_keys:
        real = per_step_real.get(sk, set())
        prot = per_step_protected.get(sk, set())
        pref = per_step_prefetch.get(sk, set())
        protected_sizes.append(len(prot))
        prefetch_sizes.append(len(pref))
        if real:
            protected_hit += _safe_div(len(real & prot), len(real))
            prefetch_hit += _safe_div(len(real & pref), len(real))

    out["protected_set_avg_size_per_decode_step"] = _safe_div(sum(protected_sizes), len(protected_sizes))
    out["protected_set_hit_rate"] = _safe_div(protected_hit, len(step_keys))
    out["prefetch_candidate_avg_size_per_decode_step"] = _safe_div(sum(prefetch_sizes), len(prefetch_sizes))
    out["prefetch_candidate_hit_rate"] = _safe_div(prefetch_hit, len(step_keys))
    out["num_rows"] = total
    out["num_decode_steps"] = len(step_keys)

    (out_dir / "decode_protected_set_analysis.json").write_text(
        json.dumps(out, ensure_ascii=True, indent=2) + "\n", encoding="utf-8"
    )

    md = [
        "# Decode Protected Set Analysis",
        "",
        f"- high_coverage_ratio: {out['high_coverage_ratio']:.6f}",
        f"- high_top2_hit_rate: {out['high_top2_hit_rate']:.6f}",
        f"- high_any_hit_rate: {out['high_any_hit_rate']:.6f}",
        f"- mid_coverage_ratio: {out['mid_coverage_ratio']:.6f}",
        f"- mid_top2_hit_rate: {out['mid_top2_hit_rate']:.6f}",
        f"- mid_any_hit_rate: {out['mid_any_hit_rate']:.6f}",
        f"- low_coverage_ratio: {out['low_coverage_ratio']:.6f}",
        f"- low_top2_hit_rate: {out['low_top2_hit_rate']:.6f}",
        f"- low_any_hit_rate: {out['low_any_hit_rate']:.6f}",
        f"- protected_set_avg_size_per_decode_step: {out['protected_set_avg_size_per_decode_step']:.6f}",
        f"- protected_set_hit_rate: {out['protected_set_hit_rate']:.6f}",
        f"- prefetch_candidate_avg_size_per_decode_step: {out['prefetch_candidate_avg_size_per_decode_step']:.6f}",
        f"- prefetch_candidate_hit_rate: {out['prefetch_candidate_hit_rate']:.6f}",
    ]
    (out_dir / "decode_protected_set_analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"[Info] Loaded rows: {total}")
    print(f"[Info] Wrote: {out_dir / 'decode_protected_set_analysis.json'}")
    print(f"[Info] Wrote: {out_dir / 'decode_protected_set_analysis.md'}")


if __name__ == "__main__":
    main()
