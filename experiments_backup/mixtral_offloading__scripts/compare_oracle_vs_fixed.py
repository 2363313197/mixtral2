#!/usr/bin/env python3
import argparse
import csv
import math
from collections import defaultdict


def safe_float(x):
    try:
        if x is None or x == "":
            return None
        return float(x)
    except Exception:
        return None


def mean_or_nan(lst):
    if not lst:
        return float('nan')
    return sum(lst) / len(lst)


def format_num(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return 'N/A'
    return f"{x:.6f}" if isinstance(x, float) else str(x)


def pct_str(x):
    if x is None:
        return 'N/A'
    if isinstance(x, str):
        return x
    return f"{x:.2f}%"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-path', required=True)
    parser.add_argument('--output-path', required=True)
    args = parser.parse_args()

    metrics = [
        'estimated_p99_iteration_cost',
        'total_expert_loads',
        'tbt_budget_violation_rate',
        'estimated_avg_iteration_cost',
        'total_evictions',
        'cache_hit_rate',
    ]

    data = defaultdict(lambda: defaultdict(list))

    with open(args.input_path, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            strategy = row.get('strategy')
            if strategy is None:
                continue
            # treat 'adaptive_axis' as alias of 'adaptive_oracle_axis'
            if strategy == 'adaptive_axis':
                continue
            for m in metrics:
                v = safe_float(row.get(m))
                if v is not None:
                    data[strategy][m].append(v)

    # compute averages per strategy
    avg = {}
    for strat, vals in data.items():
        avg[strat] = {}
        for m in metrics:
            lst = vals.get(m, [])
            avg[strat][m] = mean_or_nan(lst)

    # prepare table 1
    header1 = [
        'strategy',
        'avg_p99',
        'avg_total_loads',
        'avg_violation_rate',
        'avg_iteration_cost',
        'avg_evictions',
        'avg_cache_hit_rate',
    ]

    lines = []
    lines.append('Table 1: 各策略平均指标')
    lines.append(','.join(header1))
    for strat in sorted(avg.keys()):
        row = avg[strat]
        line = [
            strat,
            format_num(row.get('estimated_p99_iteration_cost')),
            format_num(row.get('total_expert_loads')),
            format_num(row.get('tbt_budget_violation_rate')),
            format_num(row.get('estimated_avg_iteration_cost')),
            format_num(row.get('total_evictions')),
            format_num(row.get('cache_hit_rate')),
        ]
        lines.append(','.join(line))

    # table 2: improvements of adaptive_oracle_axis vs baselines
    baseline_strategies = [
        'token_axis_baseline',
        'layer_axis_baseline',
        'hybrid_axis',
    ]

    adaptive = avg.get('adaptive_oracle_axis')
    lines.append('')
    lines.append('Table 2: adaptive_oracle_axis 相比固定调度轴的提升百分比')
    header2 = [
        'baseline_strategy',
        'p99_improvement_pct',
        'loads_improvement_pct',
        'violation_rate_improvement_pct',
        'avg_iteration_cost_improvement_pct',
        'evictions_improvement_pct',
        'cache_hit_rate_improvement_pct',
    ]
    lines.append(','.join(header2))

    def calc_improvement_lower_is_better(base, adapt):
        if base is None or math.isnan(base) or adapt is None or math.isnan(adapt):
            return None
        if base == 0:
            return 'N/A'
        return (base - adapt) / base * 100.0

    def calc_improvement_higher_is_better(base, adapt):
        if base is None or math.isnan(base) or adapt is None or math.isnan(adapt):
            return None
        if base == 0:
            return 'N/A'
        return (adapt - base) / base * 100.0

    improvements = {}
    for base in baseline_strategies:
        row = avg.get(base)
        if row is None:
            improvements[base] = None
            continue
        imp = {}
        imp['p99'] = calc_improvement_lower_is_better(row.get('estimated_p99_iteration_cost'), adaptive.get('estimated_p99_iteration_cost') if adaptive else None)
        imp['loads'] = calc_improvement_lower_is_better(row.get('total_expert_loads'), adaptive.get('total_expert_loads') if adaptive else None)
        imp['violation'] = calc_improvement_lower_is_better(row.get('tbt_budget_violation_rate'), adaptive.get('tbt_budget_violation_rate') if adaptive else None)
        imp['avg_iter_cost'] = calc_improvement_lower_is_better(row.get('estimated_avg_iteration_cost'), adaptive.get('estimated_avg_iteration_cost') if adaptive else None)
        imp['evictions'] = calc_improvement_lower_is_better(row.get('total_evictions'), adaptive.get('total_evictions') if adaptive else None)
        imp['cache_hit'] = calc_improvement_higher_is_better(row.get('cache_hit_rate'), adaptive.get('cache_hit_rate') if adaptive else None)
        improvements[base] = imp
        line = [
            base,
            pct_str(imp['p99']),
            pct_str(imp['loads']),
            pct_str(imp['violation']),
            pct_str(imp['avg_iter_cost']),
            pct_str(imp['evictions']),
            pct_str(imp['cache_hit']),
        ]
        lines.append(','.join(line))

    lines.append('')
    # short Chinese conclusions
    lines.append('结论:')
    for base in baseline_strategies:
        imp = improvements.get(base)
        if imp is None:
            lines.append(f"相比 {base}，没有足够数据计算改进。")
            continue
        def pct_or_na(x):
            if x == 'N/A':
                return 'N/A'
            if x is None:
                return 'N/A'
            return f"{x:.2f}%"

        p99_s = pct_or_na(imp['p99'])
        loads_s = pct_or_na(imp['loads'])
        viol_s = pct_or_na(imp['violation'])
        lines.append(f"相比 {base}，adaptive_oracle_axis 的 P99 降低 {p99_s}，expert loads 降低 {loads_s}，violation rate 降低 {viol_s}。")

    out_text = '\n'.join(lines)

    with open(args.output_path, 'w') as out:
        out.write(out_text)

    print(out_text)


if __name__ == '__main__':
    main()
#!/usr/bin/env python3
import argparse
import csv
from collections import defaultdict
from pathlib import Path

FIXED = ["token_axis_baseline", "layer_axis_baseline", "hybrid_axis"]
ORACLE = "adaptive_oracle_axis"
KEEP = set(FIXED + [ORACLE])

METRICS = [
    "estimated_p99_iteration_cost",
    "total_expert_loads",
    "tbt_budget_violation_rate",
    "estimated_avg_iteration_cost",
    "total_evictions",
    "cache_hit_rate",
]

RENAME = {
    "estimated_p99_iteration_cost": "avg_p99",
    "total_expert_loads": "avg_total_loads",
    "tbt_budget_violation_rate": "avg_violation_rate",
    "estimated_avg_iteration_cost": "avg_iteration_cost",
    "total_evictions": "avg_evictions",
    "cache_hit_rate": "avg_cache_hit_rate",
}


def to_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def safe_improve_low(baseline, oracle):
    if baseline is None or baseline == 0:
        return "N/A"
    return (baseline - oracle) / baseline * 100.0


def safe_improve_high(baseline, oracle):
    if baseline is None or baseline == 0:
        return "N/A"
    return (oracle - baseline) / baseline * 100.0


def fmt_num(x):
    if x is None:
        return "NaN"
    return f"{x:.6f}"


def fmt_pct(x):
    if isinstance(x, str):
        return x
    if x is None:
        return "N/A"
    return f"{x:.2f}%"


def compute(input_path: Path):
    sums = defaultdict(lambda: {m: 0.0 for m in METRICS})
    counts = defaultdict(lambda: {m: 0 for m in METRICS})

    with input_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            strategy = row.get("strategy")
            if strategy == "adaptive_axis":
                continue
            if strategy not in KEEP:
                continue

            for m in METRICS:
                v = to_float(row.get(m))
                if v is None:
                    continue
                sums[strategy][m] += v
                counts[strategy][m] += 1

    means = {}
    for s in FIXED + [ORACLE]:
        if s not in sums:
            continue
        means[s] = {}
        for m in METRICS:
            c = counts[s][m]
            means[s][RENAME[m]] = (sums[s][m] / c) if c > 0 else None

    improvements = []
    if ORACLE in means:
        ora = means[ORACLE]
        for b in FIXED:
            if b not in means:
                continue
            base = means[b]
            improvements.append(
                {
                    "baseline_strategy": b,
                    "p99_improvement_pct": safe_improve_low(base["avg_p99"], ora["avg_p99"]),
                    "loads_improvement_pct": safe_improve_low(base["avg_total_loads"], ora["avg_total_loads"]),
                    "violation_rate_improvement_pct": safe_improve_low(base["avg_violation_rate"], ora["avg_violation_rate"]),
                    "avg_iteration_cost_improvement_pct": safe_improve_low(base["avg_iteration_cost"], ora["avg_iteration_cost"]),
                    "evictions_improvement_pct": safe_improve_low(base["avg_evictions"], ora["avg_evictions"]),
                    "cache_hit_rate_improvement_pct": safe_improve_high(base["avg_cache_hit_rate"], ora["avg_cache_hit_rate"]),
                }
            )

    return means, improvements


def render(means, improvements):
    cols1 = [
        "strategy",
        "avg_p99",
        "avg_total_loads",
        "avg_violation_rate",
        "avg_iteration_cost",
        "avg_evictions",
        "avg_cache_hit_rate",
    ]
    cols2 = [
        "baseline_strategy",
        "p99_improvement_pct",
        "loads_improvement_pct",
        "violation_rate_improvement_pct",
        "avg_iteration_cost_improvement_pct",
        "evictions_improvement_pct",
        "cache_hit_rate_improvement_pct",
    ]

    lines = []
    lines.append("表 1：各策略平均指标")
    lines.append("\t".join(cols1))
    for s in FIXED + [ORACLE]:
        if s not in means:
            continue
        r = means[s]
        lines.append(
            "\t".join(
                [
                    s,
                    fmt_num(r["avg_p99"]),
                    fmt_num(r["avg_total_loads"]),
                    fmt_num(r["avg_violation_rate"]),
                    fmt_num(r["avg_iteration_cost"]),
                    fmt_num(r["avg_evictions"]),
                    fmt_num(r["avg_cache_hit_rate"]),
                ]
            )
        )

    lines.append("")
    lines.append("表 2：adaptive_oracle_axis 相比固定调度轴的提升百分比")
    lines.append("\t".join(cols2))
    for r in improvements:
        lines.append(
            "\t".join(
                [
                    r["baseline_strategy"],
                    fmt_pct(r["p99_improvement_pct"]),
                    fmt_pct(r["loads_improvement_pct"]),
                    fmt_pct(r["violation_rate_improvement_pct"]),
                    fmt_pct(r["avg_iteration_cost_improvement_pct"]),
                    fmt_pct(r["evictions_improvement_pct"]),
                    fmt_pct(r["cache_hit_rate_improvement_pct"]),
                ]
            )
        )

    lines.append("")
    for r in improvements:
        lines.append(
            f"相比 {r['baseline_strategy']}，adaptive_oracle_axis 的 P99 降低 {fmt_pct(r['p99_improvement_pct'])}，"
            f"expert loads 降低 {fmt_pct(r['loads_improvement_pct'])}，"
            f"violation rate 降低 {fmt_pct(r['violation_rate_improvement_pct'])}。"
        )

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-path", required=True)
    parser.add_argument("--output-path", required=True)
    args = parser.parse_args()

    means, improvements = compute(Path(args.input_path))
    text = render(means, improvements)

    out = Path(args.output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")

    print(text, end="")
    print(f"\n[written] {out}")


if __name__ == "__main__":
    main()
