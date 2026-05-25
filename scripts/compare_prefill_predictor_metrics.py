#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict


METRIC_KEYS = [
    "top1_exact_acc",
    "top2_set_acc",
    "top2_hit_rate",
    "any_hit_rate",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare random vs trained prefill predictor metrics")
    parser.add_argument("--random-metrics", required=True)
    parser.add_argument("--trained-metrics", required=True)
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def pct_improvement(base: float, improved: float) -> float:
    if abs(base) < 1e-12:
        return 0.0
    return (improved - base) / base * 100.0


def summarize_distance(random_d: Dict[str, float], trained_d: Dict[str, float]) -> Dict[str, float]:
    out: Dict[str, float] = {
        "num_tokens_random": random_d.get("num_tokens", 0),
        "num_tokens_trained": trained_d.get("num_tokens", 0),
    }

    for key in METRIC_KEYS:
        r = float(random_d.get(key, 0.0))
        t = float(trained_d.get(key, 0.0))
        out[f"{key}_random"] = r
        out[f"{key}_trained"] = t

        abs_imp = t - r
        pct_imp = pct_improvement(r, t)

        out[f"{key}_improvement_abs"] = abs_imp
        out[f"{key}_improvement_pct"] = pct_imp

    # explicit keys requested by task wording
    out["top1_exact_acc_improvement_abs"] = out["top1_exact_acc_improvement_abs"]
    out["top1_exact_acc_improvement_pct"] = out["top1_exact_acc_improvement_pct"]
    out["top2_set_acc_improvement_abs"] = out["top2_set_acc_improvement_abs"]
    out["top2_set_acc_improvement_pct"] = out["top2_set_acc_improvement_pct"]
    out["top2_hit_rate_improvement_abs"] = out["top2_hit_rate_improvement_abs"]
    out["top2_hit_rate_improvement_pct"] = out["top2_hit_rate_improvement_pct"]
    out["any_hit_rate_improvement_abs"] = out["any_hit_rate_improvement_abs"]
    out["any_hit_rate_improvement_pct"] = out["any_hit_rate_improvement_pct"]
    return out


def print_table(distance_name: str, summary: Dict[str, float]) -> None:
    print(f"[{distance_name}]")
    print("metric                 random      trained     abs_improve   pct_improve")
    for key in METRIC_KEYS:
        r = summary[f"{key}_random"]
        t = summary[f"{key}_trained"]
        a = summary[f"{key}_improvement_abs"]
        p = summary[f"{key}_improvement_pct"]
        print(f"{key:<22} {r:>10.6f} {t:>11.6f} {a:>12.6f} {p:>11.2f}%")
    print(
        f"num_tokens             {int(summary['num_tokens_random']):>10d} "
        f"{int(summary['num_tokens_trained']):>11d}"
    )
    print()


def main() -> None:
    args = parse_args()

    random_path = Path(args.random_metrics)
    trained_path = Path(args.trained_metrics)
    out_path = Path(args.output_json)

    random_metrics = json.loads(random_path.read_text(encoding="utf-8"))
    trained_metrics = json.loads(trained_path.read_text(encoding="utf-8"))

    d1 = summarize_distance(random_metrics["distance_1"], trained_metrics["distance_1"])
    d2 = summarize_distance(random_metrics["distance_2"], trained_metrics["distance_2"])

    result = {
        "random_metrics_path": str(random_path),
        "trained_metrics_path": str(trained_path),
        "distance_1": d1,
        "distance_2": d2,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")

    print_table("distance=1", d1)
    print_table("distance=2", d2)
    print(f"[Info] Saved comparison json to: {out_path}")


if __name__ == "__main__":
    main()
