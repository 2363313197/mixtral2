#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple


LayerStepKey = Tuple[int, int]  # (decode_step_idx, target_layer)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze conservative decode protected_set/prefetch strategies")
    p.add_argument(
        "--details-jsonl",
        default="/root/autodl-tmp/eval_decode_predictor_bce/decode_predictor_details.jsonl",
    )
    p.add_argument(
        "--output-dir",
        default="/root/autodl-tmp/eval_decode_predictor_bce/decode_conservative_protected_set",
    )
    return p.parse_args()


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def _read_rows(path: Path) -> List[Dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _real_map(rows: List[Dict]) -> Dict[LayerStepKey, Set[int]]:
    out: Dict[LayerStepKey, Set[int]] = defaultdict(set)
    for r in rows:
        k = (int(r["decode_step_idx"]), int(r["target_layer"]))
        out[k].update([int(r["real_top2"][0]), int(r["real_top2"][1])])
    return out


def _metrics(protected: Dict[LayerStepKey, Set[int]], pref: Dict[LayerStepKey, Set[int]], real: Dict[LayerStepKey, Set[int]]) -> Dict:
    keys = sorted(set(real.keys()) | set(protected.keys()) | set(pref.keys()))
    n = len(keys)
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
            "protected_efficiency": 0.0,
            "prefetch_efficiency": 0.0,
        }
    prot_sz = pref_sz = 0.0
    prot_hit = pref_hit = 0.0
    prot_cov = pref_cov = 0.0
    empty_prot = empty_pref = 0
    for k in keys:
        p = protected.get(k, set())
        c = pref.get(k, set())
        r = real.get(k, set())
        prot_sz += len(p)
        pref_sz += len(c)
        if len(p) == 0:
            empty_prot += 1
        if len(c) == 0:
            empty_pref += 1
        ip = len(r & p)
        ic = len(r & c)
        prot_hit += 1.0 if ip > 0 else 0.0
        pref_hit += 1.0 if ic > 0 else 0.0
        prot_cov += _safe_div(ip, max(len(r), 1))
        pref_cov += _safe_div(ic, max(len(r), 1))

    avg_ps = _safe_div(prot_sz, n)
    avg_cs = _safe_div(pref_sz, n)
    prot_cov_rate = _safe_div(prot_cov, n)
    pref_cov_rate = _safe_div(pref_cov, n)
    return {
        "num_layer_steps": n,
        "avg_protected_set_size_per_layer_step": avg_ps,
        "avg_prefetch_candidate_size_per_layer_step": avg_cs,
        "protected_set_hit_rate": _safe_div(prot_hit, n),
        "protected_set_top2_coverage": prot_cov_rate,
        "prefetch_candidate_hit_rate": _safe_div(pref_hit, n),
        "prefetch_candidate_top2_coverage": pref_cov_rate,
        "empty_protected_set_ratio": _safe_div(empty_prot, n),
        "empty_prefetch_candidate_ratio": _safe_div(empty_pref, n),
        "protected_efficiency": _safe_div(prot_cov_rate, avg_ps),
        "prefetch_efficiency": _safe_div(pref_cov_rate, avg_cs),
    }


def _by_layer_metrics(protected: Dict[LayerStepKey, Set[int]], pref: Dict[LayerStepKey, Set[int]], real: Dict[LayerStepKey, Set[int]]) -> Dict[int, Dict]:
    layers = sorted({k[1] for k in set(real) | set(protected) | set(pref)})
    out = {}
    for layer in layers:
        ks = [k for k in real.keys() if k[1] == layer]
        rmap = {k: real[k] for k in ks}
        pmap = {k: protected.get(k, set()) for k in ks}
        cmap = {k: pref.get(k, set()) for k in ks}
        out[layer] = _metrics(pmap, cmap, rmap)
    return out


def _init_sets(rows: List[Dict]) -> Tuple[Dict[LayerStepKey, Set[int]], Dict[LayerStepKey, Set[int]]]:
    keys = {(int(r["decode_step_idx"]), int(r["target_layer"])) for r in rows}
    return {k: set() for k in keys}, {k: set() for k in keys}


def strategy_A(rows: List[Dict], threshold: float):
    p, c = _init_sets(rows)
    for r in rows:
        if float(r["confidence_sum_top2"]) >= threshold:
            k = (int(r["decode_step_idx"]), int(r["target_layer"]))
            ex = [int(r["pred_top2"][0]), int(r["pred_top2"][1])]
            p[k].update(ex)
            c[k].update(ex)
    return p, c


def strategy_B(rows: List[Dict], threshold: float):
    p, c = _init_sets(rows)
    for r in rows:
        if float(r["confidence_top1"]) >= threshold:
            k = (int(r["decode_step_idx"]), int(r["target_layer"]))
            e1 = int(r["pred_top2"][0])
            p[k].add(e1)
            c[k].add(e1)
    return p, c


def strategy_C(rows: List[Dict], top1_th: float, margin_th: float):
    p, c = _init_sets(rows)
    for r in rows:
        k = (int(r["decode_step_idx"]), int(r["target_layer"]))
        e1, e2 = int(r["pred_top2"][0]), int(r["pred_top2"][1])
        if float(r["confidence_top1"]) >= top1_th:
            p[k].add(e1)
            c[k].add(e1)
        if float(r["confidence_margin_2_3"]) >= margin_th:
            p[k].add(e2)
            c[k].add(e2)
    return p, c


def strategy_D(rows: List[Dict], k_budget: int):
    # score per (step,layer,expert) = max confidence assigned to that expert among predictions
    score_map: Dict[LayerStepKey, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
    for r in rows:
        k = (int(r["decode_step_idx"]), int(r["target_layer"]))
        e1, e2 = int(r["pred_top2"][0]), int(r["pred_top2"][1])
        s1 = float(r["confidence_top1"])
        s2 = float(r["confidence_top2"])
        if s1 > score_map[k][e1]:
            score_map[k][e1] = s1
        if s2 > score_map[k][e2]:
            score_map[k][e2] = s2
    p, c = _init_sets(rows)
    for k, emap in score_map.items():
        ranked = sorted(emap.items(), key=lambda x: (-x[1], x[0]))
        keep = [e for e, _ in ranked[:k_budget]]
        p[k].update(keep)
        c[k].update(keep[: min(k_budget, 2)])
    return p, c


def strategy_E(rows: List[Dict]):
    # hybrid conservative with cap=2
    score_map: Dict[LayerStepKey, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
    prefetch_score_map: Dict[LayerStepKey, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
    for r in rows:
        k = (int(r["decode_step_idx"]), int(r["target_layer"]))
        e1, e2 = int(r["pred_top2"][0]), int(r["pred_top2"][1])
        c1 = float(r["confidence_top1"])
        csum = float(r["confidence_sum_top2"])
        margin = float(r["confidence_margin_2_3"])
        if c1 >= 0.7:
            score_map[k][e1] = max(score_map[k][e1], c1)
        if csum >= 0.8 and margin >= 0.05:
            score_map[k][e2] = max(score_map[k][e2], float(r["confidence_top2"]))
        # prefetch stricter
        if c1 >= 0.8:
            prefetch_score_map[k][e1] = max(prefetch_score_map[k][e1], c1)
        if csum >= 0.8 and margin >= 0.05:
            prefetch_score_map[k][e2] = max(prefetch_score_map[k][e2], float(r["confidence_top2"]))

    p, c = _init_sets(rows)
    for k in p.keys():
        ranked_p = sorted(score_map[k].items(), key=lambda x: (-x[1], x[0]))[:2]
        ranked_c = sorted(prefetch_score_map[k].items(), key=lambda x: (-x[1], x[0]))[:2]
        p[k].update([e for e, _ in ranked_p])
        c[k].update([e for e, _ in ranked_c])
    return p, c


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = _read_rows(Path(args.details_jsonl))
    real = _real_map(rows)

    results = []
    by_layer_rows = []

    # A
    for th in [0.7, 0.8, 0.9, 0.95]:
        p, c = strategy_A(rows, th)
        m = _metrics(p, c, real)
        name = "top2_conf_threshold_baseline"
        rec = {"strategy": name, "param_key": "confidence_sum_top2_threshold", "param_value": th, **m}
        results.append(rec)
        bl = _by_layer_metrics(p, c, real)
        for layer, lm in bl.items():
            by_layer_rows.append({"strategy": name, "param_key": "confidence_sum_top2_threshold", "param_value": th, "target_layer": layer, **lm})

    # B
    for th in [0.5, 0.7, 0.8, 0.9]:
        p, c = strategy_B(rows, th)
        m = _metrics(p, c, real)
        name = "top1_only"
        rec = {"strategy": name, "param_key": "confidence_top1_threshold", "param_value": th, **m}
        results.append(rec)
        bl = _by_layer_metrics(p, c, real)
        for layer, lm in bl.items():
            by_layer_rows.append({"strategy": name, "param_key": "confidence_top1_threshold", "param_value": th, "target_layer": layer, **lm})

    # C
    for mth in [0.02, 0.05, 0.1, 0.2]:
        p, c = strategy_C(rows, top1_th=0.7, margin_th=mth)
        m = _metrics(p, c, real)
        name = "top1_plus_margin_top2"
        rec = {"strategy": name, "param_key": "margin_threshold", "param_value": mth, "confidence_top1_threshold": 0.7, **m}
        results.append(rec)
        bl = _by_layer_metrics(p, c, real)
        for layer, lm in bl.items():
            by_layer_rows.append({"strategy": name, "param_key": "margin_threshold", "param_value": mth, "target_layer": layer, **lm})

    # D
    for k in [1, 2, 3, 4]:
        p, c = strategy_D(rows, k_budget=k)
        m = _metrics(p, c, real)
        name = "budgeted_topk_per_layer"
        rec = {"strategy": name, "param_key": "K", "param_value": k, **m}
        results.append(rec)
        bl = _by_layer_metrics(p, c, real)
        for layer, lm in bl.items():
            by_layer_rows.append({"strategy": name, "param_key": "K", "param_value": k, "target_layer": layer, **lm})

    # E
    p, c = strategy_E(rows)
    m = _metrics(p, c, real)
    name = "hybrid_conservative"
    rec = {"strategy": name, "param_key": "fixed", "param_value": "top1>=0.7,top2(csum>=0.8&margin>=0.05),cap2", **m}
    results.append(rec)
    bl = _by_layer_metrics(p, c, real)
    for layer, lm in bl.items():
        by_layer_rows.append({"strategy": name, "param_key": "fixed", "param_value": "hybrid", "target_layer": layer, **lm})

    # write compare
    (out_dir / "conservative_strategy_compare.json").write_text(
        json.dumps(results, ensure_ascii=True, indent=2) + "\n", encoding="utf-8"
    )
    with (out_dir / "conservative_strategy_compare.csv").open("w", encoding="utf-8", newline="") as f:
        fields = sorted({k for r in results for k in r.keys()})
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow(r)

    with (out_dir / "by_layer_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        fields = sorted({k for r in by_layer_rows for k in r.keys()})
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in by_layer_rows:
            w.writerow(r)

    # summary picks
    # target: avg_protected_set_size in [1,2], maximize hit first then efficiency
    candidates_1_2 = [
        r for r in results
        if 1.0 <= r["avg_protected_set_size_per_layer_step"] <= 2.0
    ]
    best_1_2 = None
    if candidates_1_2:
        best_1_2 = sorted(
            candidates_1_2,
            key=lambda x: (-x["protected_set_hit_rate"], -x["protected_set_top2_coverage"], -x["protected_efficiency"]),
        )[0]

    best_eff = sorted(results, key=lambda x: x["protected_efficiency"], reverse=True)[0]
    top1_only_best = sorted([r for r in results if r["strategy"] == "top1_only"], key=lambda x: x["protected_set_top2_coverage"], reverse=True)[0]
    top2_base_best = sorted([r for r in results if r["strategy"] == "top2_conf_threshold_baseline"], key=lambda x: x["protected_set_top2_coverage"], reverse=True)[0]
    margin_best = sorted([r for r in results if r["strategy"] == "top1_plus_margin_top2"], key=lambda x: x["protected_efficiency"], reverse=True)[0]
    budget_rows = sorted([r for r in results if r["strategy"] == "budgeted_topk_per_layer"], key=lambda x: x["param_value"])
    hybrid_row = [r for r in results if r["strategy"] == "hybrid_conservative"][0]

    md = ["# Conservative Decode Protected Set Summary", ""]
    if best_1_2:
        md.append("## Size 1~2 Best")
        md.append(f"- strategy={best_1_2['strategy']}, param={best_1_2['param_key']}={best_1_2['param_value']}")
        md.append(f"- avg_protected_size={best_1_2['avg_protected_set_size_per_layer_step']:.4f}, protected_hit={best_1_2['protected_set_hit_rate']:.4f}, protected_cov={best_1_2['protected_set_top2_coverage']:.4f}")
    else:
        md.append("## Size 1~2 Best")
        md.append("- No strategy landed in avg_protected_set_size within [1,2].")

    md.append("")
    md.append("## Highest Efficiency")
    md.append(f"- strategy={best_eff['strategy']}, param={best_eff['param_key']}={best_eff['param_value']}, protected_efficiency={best_eff['protected_efficiency']:.4f}")

    md.append("")
    md.append("## Top1-only Check")
    md.append(f"- best top1_only: th={top1_only_best['param_value']}, size={top1_only_best['avg_protected_set_size_per_layer_step']:.4f}, cov={top1_only_best['protected_set_top2_coverage']:.4f}, hit={top1_only_best['protected_set_hit_rate']:.4f}")

    md.append("")
    md.append("## Margin vs Direct Top2 Threshold")
    md.append(f"- best top1_plus_margin_top2: margin={margin_best['param_value']}, size={margin_best['avg_protected_set_size_per_layer_step']:.4f}, cov={margin_best['protected_set_top2_coverage']:.4f}, eff={margin_best['protected_efficiency']:.4f}")
    md.append(f"- best top2_conf_threshold_baseline: th={top2_base_best['param_value']}, size={top2_base_best['avg_protected_set_size_per_layer_step']:.4f}, cov={top2_base_best['protected_set_top2_coverage']:.4f}, eff={top2_base_best['protected_efficiency']:.4f}")

    md.append("")
    md.append("## Budgeted TopK Tradeoff")
    for r in budget_rows:
        md.append(f"- K={r['param_value']}: size={r['avg_protected_set_size_per_layer_step']:.4f}, cov={r['protected_set_top2_coverage']:.4f}, hit={r['protected_set_hit_rate']:.4f}, eff={r['protected_efficiency']:.4f}")

    md.append("")
    md.append("## Hybrid Conservative")
    md.append(f"- size={hybrid_row['avg_protected_set_size_per_layer_step']:.4f}, prefetch_size={hybrid_row['avg_prefetch_candidate_size_per_layer_step']:.4f}, cov={hybrid_row['protected_set_top2_coverage']:.4f}, prefetch_cov={hybrid_row['prefetch_candidate_top2_coverage']:.4f}, eff={hybrid_row['protected_efficiency']:.4f}")

    md.append("")
    md.append("## Recommended Rule")
    rec = best_1_2 if best_1_2 else best_eff
    md.append(f"- protected_set: use `{rec['strategy']}` with `{rec['param_key']}={rec['param_value']}`")
    md.append(f"- prefetch_candidate: same rule but cap per layer-step to <=2 experts (or use hybrid conservative prefetch gating).")

    (out_dir / "conservative_strategy_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"[Info] Loaded rows: {len(rows)}")
    print(f"[Info] Wrote: {out_dir / 'conservative_strategy_compare.json'}")
    print(f"[Info] Wrote: {out_dir / 'conservative_strategy_compare.csv'}")
    print(f"[Info] Wrote: {out_dir / 'conservative_strategy_summary.md'}")
    print(f"[Info] Wrote: {out_dir / 'by_layer_metrics.csv'}")


if __name__ == "__main__":
    main()
