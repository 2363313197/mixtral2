#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", required=True)
    p.add_argument("--history", required=True)
    p.add_argument("--output-json", required=True)
    p.add_argument("--output-md", required=True)
    return p.parse_args()


def _get(d, path, default=0.0):
    cur = d
    for k in path:
        if k not in cur:
            return default
        cur = cur[k]
    return cur


def _cmp(base, hist):
    abs_impr = hist - base
    pct_impr = (abs_impr / base * 100.0) if base != 0 else 0.0
    return {"baseline": base, "history": hist, "abs_improvement": abs_impr, "pct_improvement": pct_impr}


def main():
    args = parse_args()
    b = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    h = json.loads(Path(args.history).read_text(encoding="utf-8"))

    fields = [
        ("top1_exact_acc", ["overall", "top1_exact_acc"]),
        ("top2_set_acc", ["overall", "top2_set_acc"]),
        ("top2_hit_rate", ["overall", "top2_hit_rate"]),
        ("any_hit_rate", ["overall", "any_hit_rate"]),
        ("conf_0.5_selected_top2_hit_rate", ["confidence_thresholds", "0.5", "selected_top2_hit_rate"]),
        ("conf_0.7_selected_top2_hit_rate", ["confidence_thresholds", "0.7", "selected_top2_hit_rate"]),
    ]

    out = {"distance_1": {}, "distance_2": {}}
    for dist_key in ["distance_1", "distance_2"]:
        for name, suffix in fields:
            bv = float(_get(b, [dist_key] + suffix, 0.0))
            hv = float(_get(h, [dist_key] + suffix, 0.0))
            out[dist_key][name] = _cmp(bv, hv)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")

    lines = ["# Decode Predictor History Comparison", ""]
    for dk in ["distance_1", "distance_2"]:
        lines.append(f"## {dk}")
        lines.append("| metric | baseline | history | abs_impr | pct_impr(%) |")
        lines.append("|---|---:|---:|---:|---:|")
        for metric, vals in out[dk].items():
            lines.append(
                f"| {metric} | {vals['baseline']:.6f} | {vals['history']:.6f} | {vals['abs_improvement']:.6f} | {vals['pct_improvement']:.2f} |"
            )
        lines.append("")

    Path(args.output_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Info] wrote: {args.output_json}")
    print(f"[Info] wrote: {args.output_md}")


if __name__ == "__main__":
    main()
