#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, List, Any, Tuple


def load_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fin:
        reader = csv.DictReader(fin)
        for r in reader:
            r2 = dict(r)
            for k in [
                "cache_capacity", "token_chunk_size", "layer_group_size",
                "estimated_p99_iteration_cost", "total_expert_loads",
                "tbt_budget_violation_rate", "estimated_total_cost",
                "estimated_avg_iteration_cost", "total_expert_accesses_raw",
            ]:
                r2[k] = float(r2[k])
            rows.append(r2)
    return rows


def pct_improve(base: float, new: float) -> float:
    if base == 0:
        return 0.0
    return (base - new) / base * 100.0


def avg(vals: List[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def best_by_metric(rows: List[Dict[str, Any]], cache_capacity: int, metric: str) -> Dict[str, Any]:
    subset = [r for r in rows if int(r["cache_capacity"]) == cache_capacity]
    subset.sort(key=lambda r: r[metric])
    return subset[0]


def summarize_pairwise(
    rows: List[Dict[str, Any]],
    a_name: str,
    b_name: str,
) -> Tuple[float, float, float]:
    by_key = defaultdict(dict)
    for r in rows:
        key = (int(r["cache_capacity"]), int(r["token_chunk_size"]), int(r["layer_group_size"]), r["run_id"])
        by_key[key][r["strategy"]] = r

    p99_improve = []
    loads_improve = []
    viol_improve = []

    for _, d in by_key.items():
        if a_name in d and b_name in d:
            a = d[a_name]
            b = d[b_name]
            # improvement = b -> a
            p99_improve.append(pct_improve(b["estimated_p99_iteration_cost"], a["estimated_p99_iteration_cost"]))
            loads_improve.append(pct_improve(b["total_expert_loads"], a["total_expert_loads"]))
            viol_improve.append(pct_improve(b["tbt_budget_violation_rate"], a["tbt_budget_violation_rate"]))

    return avg(p99_improve), avg(loads_improve), avg(viol_improve)


def maybe_plot(rows: List[Dict[str, Any]], fig_dir: Path) -> List[str]:
    generated: List[str] = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return generated

    fig_dir.mkdir(parents=True, exist_ok=True)

    preferred = [
        "token_axis_baseline",
        "layer_axis_baseline",
        "adaptive_oracle_axis",
        "adaptive_cache_only_axis",
        "adaptive_history_axis",
        "adaptive_random_frontier_axis",
    ]
    rows = [r for r in rows if r["strategy"] in preferred]

    capacities = sorted(set(int(r["cache_capacity"]) for r in rows))
    strategies = [s for s in preferred if any(r["strategy"] == s for r in rows)]

    def aggregate(metric: str):
        out = defaultdict(list)
        for r in rows:
            out[(r["strategy"], int(r["cache_capacity"]))].append(float(r[metric]))
        agg = {}
        for k, vals in out.items():
            agg[k] = min(vals)
        return agg

    for metric, fname, ylabel in [
        ("estimated_p99_iteration_cost", "cache_vs_p99_ablation.png", "estimated_p99_iteration_cost (min over configs)"),
        ("total_expert_loads", "cache_vs_loads_ablation.png", "total_expert_loads (min over configs)"),
        ("tbt_budget_violation_rate", "cache_vs_violation_rate_ablation.png", "tbt_budget_violation_rate (min over configs)"),
    ]:
        agg = aggregate(metric)
        plt.figure(figsize=(8.2, 5.2))
        for s in strategies:
            ys = [agg.get((s, c), float("nan")) for c in capacities]
            plt.plot(capacities, ys, marker="o", label=s)
        plt.xlabel("cache_capacity")
        plt.ylabel(ylabel)
        plt.title(f"cache_capacity vs {metric} (ablation)")
        plt.legend(fontsize=8)
        plt.grid(True, alpha=0.3)
        out_path = fig_dir / fname
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
        generated.append(str(out_path))

    # oracle vs history gap by cache (min config per cache)
    agg_p99 = aggregate("estimated_p99_iteration_cost")
    plt.figure(figsize=(8, 5))
    gaps = []
    for c in capacities:
        o = agg_p99.get(("adaptive_oracle_axis", c), float("nan"))
        h = agg_p99.get(("adaptive_history_axis", c), float("nan"))
        gaps.append(h - o)
    plt.plot(capacities, gaps, marker="o")
    plt.axhline(0.0, linestyle="--", linewidth=1)
    plt.xlabel("cache_capacity")
    plt.ylabel("history_p99 - oracle_p99 (lower is better)")
    plt.title("Oracle vs History Adaptive Gap")
    out_path = fig_dir / "oracle_vs_history_gap.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    generated.append(str(out_path))

    return generated


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-path", required=True)
    parser.add_argument("--output-summary", required=True)
    parser.add_argument("--fig-dir", required=True)
    args = parser.parse_args()

    rows = load_rows(Path(args.input_path))

    # keep oracle alias clean in analysis aggregates
    rows = [r for r in rows if r["strategy"] != "adaptive_axis"]

    run_ids = sorted(set(r["run_id"] for r in rows))
    capacities = sorted(set(int(r["cache_capacity"]) for r in rows))
    t_sizes = sorted(set(int(r["token_chunk_size"]) for r in rows))
    l_sizes = sorted(set(int(r["layer_group_size"]) for r in rows))
    strategies = sorted(set(r["strategy"] for r in rows))

    lines: List[str] = []
    lines.append("Axis Scheduling Ablation Analysis")
    lines.append("")
    lines.append(f"total_rows: {len(rows)}")
    lines.append(f"run_ids: {run_ids}")
    lines.append(f"cache_capacities: {capacities}")
    lines.append(f"token_chunk_sizes: {t_sizes}")
    lines.append(f"layer_group_sizes: {l_sizes}")
    lines.append("")

    lines.append("Per-strategy average metrics:")
    per_strategy = {}
    for s in strategies:
        ss = [r for r in rows if r["strategy"] == s]
        avg_p99 = avg([r["estimated_p99_iteration_cost"] for r in ss])
        avg_loads = avg([r["total_expert_loads"] for r in ss])
        avg_viol = avg([r["tbt_budget_violation_rate"] for r in ss])
        per_strategy[s] = (avg_p99, avg_loads, avg_viol)
        lines.append(f"- {s}: avg_p99={avg_p99:.4f}, avg_loads={avg_loads:.2f}, avg_violation_rate={avg_viol:.4f}")
    lines.append("")

    lines.append("Best strategy per cache capacity:")
    for c in capacities:
        b_p99 = best_by_metric(rows, c, "estimated_p99_iteration_cost")
        b_load = best_by_metric(rows, c, "total_expert_loads")
        b_viol = best_by_metric(rows, c, "tbt_budget_violation_rate")
        lines.append(
            f"- cache={c}: best_p99={b_p99['strategy']}({b_p99['estimated_p99_iteration_cost']:.4f}), "
            f"best_loads={b_load['strategy']}({b_load['total_expert_loads']:.0f}), "
            f"best_violation={b_viol['strategy']}({b_viol['tbt_budget_violation_rate']:.4f})"
        )
    lines.append("")

    o_vs_h = summarize_pairwise(rows, "adaptive_oracle_axis", "adaptive_history_axis")
    o_vs_c = summarize_pairwise(rows, "adaptive_oracle_axis", "adaptive_cache_only_axis")
    h_vs_t = summarize_pairwise(rows, "adaptive_history_axis", "token_axis_baseline")
    h_vs_l = summarize_pairwise(rows, "adaptive_history_axis", "layer_axis_baseline")
    h_vs_r = summarize_pairwise(rows, "adaptive_history_axis", "adaptive_random_frontier_axis")

    lines.append("Ablation comparisons (average percent improvement of left over right):")
    lines.append(f"- adaptive_oracle_axis vs adaptive_history_axis: p99={o_vs_h[0]:.2f}%, loads={o_vs_h[1]:.2f}%, violation={o_vs_h[2]:.2f}%")
    lines.append(f"- adaptive_oracle_axis vs adaptive_cache_only_axis: p99={o_vs_c[0]:.2f}%, loads={o_vs_c[1]:.2f}%, violation={o_vs_c[2]:.2f}%")
    lines.append(f"- adaptive_history_axis vs token_axis_baseline: p99={h_vs_t[0]:.2f}%, loads={h_vs_t[1]:.2f}%, violation={h_vs_t[2]:.2f}%")
    lines.append(f"- adaptive_history_axis vs layer_axis_baseline: p99={h_vs_l[0]:.2f}%, loads={h_vs_l[1]:.2f}%, violation={h_vs_l[2]:.2f}%")
    lines.append(f"- adaptive_history_axis vs adaptive_random_frontier_axis: p99={h_vs_r[0]:.2f}%, loads={h_vs_r[1]:.2f}%, violation={h_vs_r[2]:.2f}%")
    lines.append("")

    # consistency checks
    by_setting = defaultdict(list)
    for r in rows:
        key = (r["run_id"], int(r["cache_capacity"]), int(r["token_chunk_size"]), int(r["layer_group_size"]))
        by_setting[key].append(r)
    mismatch = 0
    for _, grp in by_setting.items():
        raws = {g["total_expert_accesses_raw"] for g in grp}
        if len(raws) != 1:
            mismatch += 1
    lines.append(f"Consistency(raw accesses equal across strategies per setting): mismatches={mismatch}")

    # adaptive oracle top-5
    ao = [r for r in rows if r["strategy"] == "adaptive_oracle_axis"]
    ao.sort(key=lambda r: (r["estimated_p99_iteration_cost"], r["tbt_budget_violation_rate"], r["total_expert_loads"]))
    lines.append("")
    lines.append("adaptive_oracle_axis top-5 configs:")
    for r in ao[:5]:
        lines.append(
            f"- run={r['run_id']}, cache={int(r['cache_capacity'])}, token_chunk={int(r['token_chunk_size'])}, layer_group={int(r['layer_group_size'])}, "
            f"p99={r['estimated_p99_iteration_cost']:.4f}, violation={r['tbt_budget_violation_rate']:.4f}, loads={r['total_expert_loads']:.0f}"
        )

    lines.append("")
    lines.append("Conclusion:")
    lines.append("- adaptive_oracle_axis is an offline upper bound using candidate true expert sets.")
    lines.append("- adaptive_history_axis indicates whether prediction-based guided adaptive can approach oracle.")
    lines.append("- adaptive_cache_only_axis isolates cache-overlap heuristic value.")
    lines.append("- adaptive_random_frontier_axis is the frontier-only control to test whether guidance adds value beyond frontier constraint.")

    fig_paths = maybe_plot(rows, Path(args.fig_dir))
    lines.append("")
    lines.append("Generated figures:")
    if fig_paths:
        for p in fig_paths:
            lines.append(f"- {p}")
    else:
        lines.append("- matplotlib unavailable; no figures generated.")

    out_summary = Path(args.output_summary)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Done] Wrote summary: {out_summary}")
    print(f"[Done] Figure count: {len(fig_paths)}")


if __name__ == "__main__":
    main()
