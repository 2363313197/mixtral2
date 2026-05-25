#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare loss ablation predictor metrics")
    p.add_argument("--group-a", required=True, help="Group A metrics json path")
    p.add_argument("--group-b", required=True, help="Group B metrics json path")
    p.add_argument("--group-c", required=True, help="Group C metrics json path")
    p.add_argument("--group-d", required=True, help="Group D metrics json path")
    p.add_argument("--group-e", required=True, help="Group E metrics json path")
    p.add_argument("--output-json", default="/root/autodl-tmp/loss_ablation_compare.json")
    p.add_argument("--output-md", default="/root/autodl-tmp/loss_ablation_compare.md")
    return p.parse_args()


def _safe_pct(base: float, now: float) -> float:
    if abs(base) < 1e-12:
        return 0.0
    return (now - base) / base * 100.0


def _flat_row(model: str, distance: int, d: Dict) -> Dict:
    c05 = d.get("confidence_thresholds", {}).get("0.5", {})
    c07 = d.get("confidence_thresholds", {}).get("0.7", {})
    return {
        "model": model,
        "distance": distance,
        "top1_exact_acc": float(d.get("top1_exact_acc", 0.0)),
        "top2_set_acc": float(d.get("top2_set_acc", 0.0)),
        "top2_hit_rate": float(d.get("top2_hit_rate", 0.0)),
        "any_hit_rate": float(d.get("any_hit_rate", 0.0)),
        "num_tokens": int(d.get("num_tokens", 0)),
        "confidence_0.5_coverage": float(c05.get("coverage_ratio", 0.0)),
        "confidence_0.5_selected_top2_hit_rate": float(c05.get("selected_top2_hit_rate", 0.0)),
        "confidence_0.5_selected_any_hit_rate": float(c05.get("selected_any_hit_rate", 0.0)),
        "confidence_0.7_coverage": float(c07.get("coverage_ratio", 0.0)),
        "confidence_0.7_selected_top2_hit_rate": float(c07.get("selected_top2_hit_rate", 0.0)),
        "confidence_0.7_selected_any_hit_rate": float(c07.get("selected_any_hit_rate", 0.0)),
    }


def _improve(base: Dict, cur: Dict) -> Dict:
    out = {}
    keys = [
        "top1_exact_acc",
        "top2_hit_rate",
        "any_hit_rate",
        "confidence_0.5_selected_top2_hit_rate",
    ]
    for k in keys:
        out[f"{k}_improvement_abs"] = cur[k] - base[k]
        out[f"{k}_improvement_pct"] = _safe_pct(base[k], cur[k])
    return out


def main() -> None:
    args = parse_args()
    models: List[Tuple[str, str]] = [
        ("Group A BCE only", args.group_a),
        ("Group B BCE+top1CE", args.group_b),
        ("Group C BCE+top1CE+top2CE", args.group_c),
        ("Group D BCE+top1CE+top2CE+KL", args.group_d),
        ("Group E BCE+top1CE+top2CE+KL+ranking", args.group_e),
    ]

    rows: List[Dict] = []
    by_model_distance: Dict[Tuple[str, int], Dict] = {}
    for model_name, path in models:
        m = json.loads(Path(path).read_text(encoding="utf-8"))
        for dist in [1, 2]:
            d = m[f"distance_{dist}"]
            row = _flat_row(model_name, dist, d)
            rows.append(row)
            by_model_distance[(model_name, dist)] = row

    result = {"rows": rows, "improvement_vs_group_a": {}}
    base_name = "Group A BCE only"
    for model_name, _ in models:
        if model_name == base_name:
            continue
        result["improvement_vs_group_a"][model_name] = {}
        for dist in [1, 2]:
            base = by_model_distance[(base_name, dist)]
            cur = by_model_distance[(model_name, dist)]
            result["improvement_vs_group_a"][model_name][f"distance_{dist}"] = _improve(base, cur)

    out_json = Path(args.output_json)
    out_md = Path(args.output_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")

    fields = [
        "model",
        "distance",
        "top1_exact_acc",
        "top2_set_acc",
        "top2_hit_rate",
        "any_hit_rate",
        "num_tokens",
        "confidence_0.5_coverage",
        "confidence_0.5_selected_top2_hit_rate",
        "confidence_0.5_selected_any_hit_rate",
        "confidence_0.7_coverage",
        "confidence_0.7_selected_top2_hit_rate",
        "confidence_0.7_selected_any_hit_rate",
    ]
    lines = []
    lines.append("| " + " | ".join(fields) + " |")
    lines.append("|" + "|".join(["---"] * len(fields)) + "|")
    for r in rows:
        vals = []
        for f in fields:
            v = r[f]
            if isinstance(v, float):
                vals.append(f"{v:.6f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")

    lines.append("")
    lines.append("## Improvement vs Group A BCE only")
    for model_name, _ in models:
        if model_name == base_name:
            continue
        lines.append(f"### {model_name}")
        for dist in [1, 2]:
            imp = result["improvement_vs_group_a"][model_name][f"distance_{dist}"]
            lines.append(f"- distance={dist}")
            lines.append(f"  - top1_exact_acc abs/pct: {imp['top1_exact_acc_improvement_abs']:.6f} / {imp['top1_exact_acc_improvement_pct']:.2f}%")
            lines.append(f"  - top2_hit_rate abs/pct: {imp['top2_hit_rate_improvement_abs']:.6f} / {imp['top2_hit_rate_improvement_pct']:.2f}%")
            lines.append(f"  - any_hit_rate abs/pct: {imp['any_hit_rate_improvement_abs']:.6f} / {imp['any_hit_rate_improvement_pct']:.2f}%")
            lines.append(f"  - confidence_0.5_selected_top2_hit_rate abs/pct: {imp['confidence_0.5_selected_top2_hit_rate_improvement_abs']:.6f} / {imp['confidence_0.5_selected_top2_hit_rate_improvement_pct']:.2f}%")
    out_md.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    print(f"[Info] Saved: {out_json}")
    print(f"[Info] Saved: {out_md}")


if __name__ == "__main__":
    main()
