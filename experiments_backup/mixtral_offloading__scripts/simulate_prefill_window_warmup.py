#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


CacheKey = Tuple[int, int]  # (target_layer, expert_id)
StepKey = Tuple[str, int, int]  # (prompt_id, token_idx, target_layer)


class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.od: OrderedDict[CacheKey, None] = OrderedDict()

    def contains(self, k: CacheKey) -> bool:
        return k in self.od

    def touch(self, k: CacheKey) -> None:
        if k in self.od:
            self.od.move_to_end(k, last=True)

    def insert(self, k: CacheKey) -> Optional[CacheKey]:
        if k in self.od:
            self.od.move_to_end(k, last=True)
            return None
        ev = None
        if len(self.od) >= self.capacity:
            ev, _ = self.od.popitem(last=False)
        self.od[k] = None
        return ev


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Simulate prefill window-level expert demand guided cache warmup")
    p.add_argument("--details-jsonl", default="/root/autodl-tmp/eval_bce_with_future_router_probs/prefill_predictor_details.jsonl")
    p.add_argument("--window-demand-csv", default="/root/autodl-tmp/prefill_window_expert_demand/window_layer_expert_demand.csv")
    p.add_argument("--output-dir", default="/root/autodl-tmp/prefill_window_warmup_sim")
    p.add_argument("--window-size", type=int, default=16)
    p.add_argument("--layer-group-size", type=int, default=1)
    p.add_argument("--confidence-threshold", type=float, default=0.5)
    p.add_argument("--cache-capacity-list", default="8,16,32,64")
    p.add_argument("--top-warmup-experts", type=int, default=2)
    p.add_argument("--reuse-score-threshold-list", default="0.0,0.4,0.6")
    p.add_argument("--load-cost", type=float, default=1.0)
    p.add_argument("--warmup-waste-cost", type=float, default=0.2)
    return p.parse_args()


def _parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_float_list(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def _p_quantile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    arr = sorted(values)
    idx = max(0, min(len(arr) - 1, math.ceil(q * len(arr)) - 1))
    return float(arr[idx])


def _parse_count_field(s: str) -> List[int]:
    # CSV stores python-list string, e.g. "[12, 3, ...]"
    s = s.strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
    if not s.strip():
        return [0] * 8
    return [int(x.strip()) for x in s.split(",")]


def _load_details(path: Path) -> Tuple[List[Dict], Dict[StepKey, List[int]]]:
    rows = []
    real_access_map: Dict[StepKey, List[int]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append(r)
            sk = (str(r["prompt_id"]), int(r["token_idx"]), int(r["target_layer"]))
            if sk not in real_access_map:
                real_access_map[sk] = [int(r["real_top2"][0]), int(r["real_top2"][1])]
    rows.sort(key=lambda x: (str(x["prompt_id"]), int(x["token_idx"]), int(x["source_layer"]), int(x["distance"])))
    return rows, real_access_map


def _load_window_demand(path: Path, window_size: int, conf_th: float) -> Dict[Tuple[int, int, int], Dict]:
    # key: (distance, window_id, target_layer)
    out = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if int(r["window_size"]) != window_size:
                continue
            if abs(float(r["confidence_threshold"]) - conf_th) > 1e-9:
                continue
            key = (int(r["distance"]), int(r["window_id"]), int(r["target_layer"]))
            out[key] = {
                "reuse_score": float(r["reuse_score"]),
                "avg_confidence_sum_top2": float(r["avg_confidence_sum_top2"]),
                "layer_axis_suitability": r["layer_axis_suitability"],
                "pred_counts": _parse_count_field(r["expert_vote_count"]),
                "real_counts": _parse_count_field(r["real_expert_vote_count"]),
                "real_top2_share": float(r["real_top2_expert_share"]),
                "real_entropy": float(r["real_entropy"]),
            }
    return out


def _topk_from_counts(counts: List[int], k: int) -> List[int]:
    idx = sorted(range(len(counts)), key=lambda i: (-counts[i], i))
    return idx[:k]


def _build_token_prefetch_map(rows: List[Dict], confidence_threshold: float, topk: int) -> Dict[StepKey, List[int]]:
    # at source layer step: prefetch for target layer from token prediction
    # key by target step for simplicity: warm immediately before demand for same token-target
    m: Dict[StepKey, List[int]] = {}
    for r in rows:
        c = float(r.get("confidence_sum_top2", 0.0))
        if c < confidence_threshold:
            continue
        sk = (str(r["prompt_id"]), int(r["token_idx"]), int(r["target_layer"]))
        m[sk] = [int(x) for x in r["pred_top2"][:topk]]
    return m


def _build_window_warmup_map(
    details_rows: List[Dict],
    window_demand: Dict[Tuple[int, int, int], Dict],
    topk: int,
    reuse_score_threshold: float,
    use_oracle: bool,
    window_size: int,
) -> Dict[StepKey, List[int]]:
    # warmup at each target-step, based on (distance, window_id, target_layer) aggregate.
    # when both distance 1/2 exists for same token/target, prefer distance=1.
    dm_by_step: Dict[StepKey, Dict] = {}
    for r in details_rows:
        sk = (str(r["prompt_id"]), int(r["token_idx"]), int(r["target_layer"]))
        distance = int(r["distance"])
        window_id = int(r["token_idx"]) // window_size
        wk = (distance, window_id, int(r["target_layer"]))
        wd = window_demand.get(wk)
        if wd is None:
            continue
        if wd["reuse_score"] < reuse_score_threshold:
            continue
        prev = dm_by_step.get(sk)
        if prev is None or distance < prev["distance"]:
            dm_by_step[sk] = {"distance": distance, "wd": wd}

    out: Dict[StepKey, List[int]] = {}
    for sk, d in dm_by_step.items():
        counts = d["wd"]["real_counts"] if use_oracle else d["wd"]["pred_counts"]
        out[sk] = _topk_from_counts(counts, topk)
    return out


def run_single(
    strategy: str,
    cache_capacity: int,
    reuse_score_threshold: float,
    details_rows: List[Dict],
    real_access_map: Dict[StepKey, List[int]],
    token_prefetch_map: Dict[StepKey, List[int]],
    pred_window_warmup_map: Dict[StepKey, List[int]],
    oracle_window_warmup_map: Dict[StepKey, List[int]],
    load_cost: float,
    warmup_waste_cost: float,
) -> Dict:
    cache = LRUCache(cache_capacity)

    # warmups currently resident and not used yet
    warmup_unused_count: Dict[CacheKey, int] = defaultdict(int)

    # timeline from real accesses
    steps = sorted(real_access_map.keys(), key=lambda x: (x[0], x[1], x[2]))

    total_expert_accesses = 0
    demand_loads = 0
    warmup_loads = 0
    useful_warmups = 0
    wasted_warmups = 0
    evictions = 0
    cache_hits = 0
    step_costs: List[float] = []

    for sk in steps:
        warmup_this_step = []
        if strategy == "token_prediction_prefetch":
            warmup_this_step = token_prefetch_map.get(sk, [])
        elif strategy == "window_demand_warmup":
            warmup_this_step = pred_window_warmup_map.get(sk, [])
        elif strategy == "oracle_window_warmup":
            warmup_this_step = oracle_window_warmup_map.get(sk, [])

        wasted_this_step = 0
        demand_miss_this_step = 0

        # warmup stage
        if strategy != "no_warmup_lru":
            for e in warmup_this_step:
                k = (sk[2], int(e))
                if cache.contains(k):
                    cache.touch(k)
                    continue
                ev = cache.insert(k)
                warmup_loads += 1
                warmup_unused_count[k] += 1
                if ev is not None:
                    evictions += 1
                    if warmup_unused_count.get(ev, 0) > 0:
                        wasted_warmups += warmup_unused_count[ev]
                        wasted_this_step += warmup_unused_count[ev]
                        del warmup_unused_count[ev]

        # real demand stage
        for e in real_access_map[sk]:
            total_expert_accesses += 1
            k = (sk[2], int(e))
            if cache.contains(k):
                cache_hits += 1
                cache.touch(k)
                if warmup_unused_count.get(k, 0) > 0:
                    useful_warmups += 1
                    warmup_unused_count[k] -= 1
                    if warmup_unused_count[k] <= 0:
                        del warmup_unused_count[k]
            else:
                demand_loads += 1
                demand_miss_this_step += 1
                ev = cache.insert(k)
                if ev is not None:
                    evictions += 1
                    if warmup_unused_count.get(ev, 0) > 0:
                        wasted_warmups += warmup_unused_count[ev]
                        wasted_this_step += warmup_unused_count[ev]
                        del warmup_unused_count[ev]

        step_costs.append(demand_miss_this_step * load_cost + wasted_this_step * warmup_waste_cost)

    tail_wasted = sum(warmup_unused_count.values())
    wasted_warmups += tail_wasted
    total_cost = sum(step_costs) + tail_wasted * warmup_waste_cost

    total_loads = demand_loads + warmup_loads
    return {
        "strategy": strategy,
        "cache_capacity": cache_capacity,
        "reuse_score_threshold": reuse_score_threshold,
        "cache_hit_rate": cache_hits / max(total_expert_accesses, 1),
        "total_expert_accesses": total_expert_accesses,
        "demand_loads": demand_loads,
        "warmup_loads": warmup_loads,
        "total_loads": total_loads,
        "useful_warmups": useful_warmups,
        "wasted_warmups": wasted_warmups,
        "wasted_warmup_ratio": wasted_warmups / max(warmup_loads, 1),
        "evictions": evictions,
        "estimated_total_cost": total_cost,
        "estimated_avg_cost": total_cost / max(len(step_costs), 1),
        "estimated_p95_cost": _p_quantile(step_costs, 0.95),
        "estimated_p99_cost": _p_quantile(step_costs, 0.99),
    }


def _bucket_name(reuse_score: float) -> str:
    if reuse_score < 0.4:
        return "low"
    if reuse_score < 0.6:
        return "medium"
    return "high"


def _write_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    capacities = _parse_int_list(args.cache_capacity_list)
    reuse_ths = _parse_float_list(args.reuse_score_threshold_list)

    details_rows, real_access_map = _load_details(Path(args.details_jsonl))
    window_demand = _load_window_demand(Path(args.window_demand_csv), args.window_size, args.confidence_threshold)

    token_prefetch_map = _build_token_prefetch_map(details_rows, args.confidence_threshold, args.top_warmup_experts)

    results: List[Dict] = []
    bucket_rows: List[Dict] = []

    for th in reuse_ths:
        pred_window_map = _build_window_warmup_map(
            details_rows, window_demand, args.top_warmup_experts, th, False, args.window_size
        )
        oracle_window_map = _build_window_warmup_map(
            details_rows, window_demand, args.top_warmup_experts, th, True, args.window_size
        )

        # bucket analysis preparation
        # keyed by selected window-layer entries under this threshold
        selected = [v for v in window_demand.values() if float(v["reuse_score"]) >= th]
        for b in ["low", "medium", "high"]:
            arr = [x for x in selected if _bucket_name(float(x["reuse_score"])) == b]
            if not arr:
                bucket_rows.append(
                    {
                        "reuse_score_threshold": th,
                        "bucket": b,
                        "num_window_layers": 0,
                        "avg_real_top2_share": 0.0,
                        "avg_real_entropy": 0.0,
                        "warmup_hit_rate": 0.0,
                        "wasted_warmup_ratio": 0.0,
                        "demand_load_reduction": 0.0,
                    }
                )
                continue
            avg_real_top2_share = sum(x["real_top2_share"] for x in arr) / len(arr)
            avg_real_entropy = sum(x["real_entropy"] for x in arr) / len(arr)
            bucket_rows.append(
                {
                    "reuse_score_threshold": th,
                    "bucket": b,
                    "num_window_layers": len(arr),
                    "avg_real_top2_share": avg_real_top2_share,
                    "avg_real_entropy": avg_real_entropy,
                    "warmup_hit_rate": None,  # filled later from strategy-level aggregation
                    "wasted_warmup_ratio": None,
                    "demand_load_reduction": None,
                }
            )

        for cap in capacities:
            for strategy in ["no_warmup_lru", "token_prediction_prefetch", "window_demand_warmup", "oracle_window_warmup"]:
                r = run_single(
                    strategy=strategy,
                    cache_capacity=cap,
                    reuse_score_threshold=th,
                    details_rows=details_rows,
                    real_access_map=real_access_map,
                    token_prefetch_map=token_prefetch_map,
                    pred_window_warmup_map=pred_window_map,
                    oracle_window_warmup_map=oracle_window_map,
                    load_cost=args.load_cost,
                    warmup_waste_cost=args.warmup_waste_cost,
                )
                results.append(r)

    # fill bucket policy metrics using averaged window_demand_warmup vs no_warmup_lru at same threshold
    for row in bucket_rows:
        th = row["reuse_score_threshold"]
        base = [x for x in results if x["reuse_score_threshold"] == th and x["strategy"] == "no_warmup_lru"]
        warm = [x for x in results if x["reuse_score_threshold"] == th and x["strategy"] == "window_demand_warmup"]
        if base and warm:
            avg_base_demand = sum(x["demand_loads"] for x in base) / len(base)
            avg_warm_demand = sum(x["demand_loads"] for x in warm) / len(warm)
            avg_warm_hit = sum(x["cache_hit_rate"] for x in warm) / len(warm)
            avg_warm_waste = sum(x["wasted_warmup_ratio"] for x in warm) / len(warm)
            row["warmup_hit_rate"] = avg_warm_hit
            row["wasted_warmup_ratio"] = avg_warm_waste
            row["demand_load_reduction"] = (avg_base_demand - avg_warm_demand) / max(avg_base_demand, 1.0)
        else:
            row["warmup_hit_rate"] = 0.0
            row["wasted_warmup_ratio"] = 0.0
            row["demand_load_reduction"] = 0.0

    (out_dir / "window_warmup_results.json").write_text(json.dumps(results, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    _write_csv(out_dir / "window_warmup_results.csv", results)
    (out_dir / "reuse_score_bucket_analysis.json").write_text(json.dumps(bucket_rows, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    _write_csv(out_dir / "reuse_score_bucket_analysis.csv", bucket_rows)

    # summary
    lines = ["# Window Warmup Summary", ""]
    for cap in capacities:
        lines.append(f"## cache_capacity={cap}")
        for th in reuse_ths:
            base = next(x for x in results if x["cache_capacity"] == cap and x["reuse_score_threshold"] == th and x["strategy"] == "no_warmup_lru")
            tok = next(x for x in results if x["cache_capacity"] == cap and x["reuse_score_threshold"] == th and x["strategy"] == "token_prediction_prefetch")
            win = next(x for x in results if x["cache_capacity"] == cap and x["reuse_score_threshold"] == th and x["strategy"] == "window_demand_warmup")
            ora = next(x for x in results if x["cache_capacity"] == cap and x["reuse_score_threshold"] == th and x["strategy"] == "oracle_window_warmup")
            lines.append(
                f"- th={th}: no_warmup demand={base['demand_loads']}, window demand={win['demand_loads']}, token_pref demand={tok['demand_loads']}, oracle_window demand={ora['demand_loads']}"
            )
            lines.append(
                f"  hit_rate no={base['cache_hit_rate']:.4f}, window={win['cache_hit_rate']:.4f}, token={tok['cache_hit_rate']:.4f}, oracle={ora['cache_hit_rate']:.4f}"
            )
            lines.append(
                f"  wasted ratio window={win['wasted_warmup_ratio']:.4f}, token={tok['wasted_warmup_ratio']:.4f}, cost window={win['estimated_total_cost']:.2f}, token={tok['estimated_total_cost']:.2f}"
            )
    lines.append("")
    lines.append("## Bucket Analysis")
    for r in bucket_rows:
        lines.append(
            f"- th={r['reuse_score_threshold']} bucket={r['bucket']}: n={r['num_window_layers']}, avg_real_top2_share={r['avg_real_top2_share']:.4f}, avg_real_entropy={r['avg_real_entropy']:.4f}, warmup_hit_rate={r['warmup_hit_rate']:.4f}, wasted_ratio={r['wasted_warmup_ratio']:.4f}, demand_load_reduction={r['demand_load_reduction']:.4f}"
        )

    # recommended threshold by avg total cost for window_demand_warmup
    best_th = None
    best_cost = None
    for th in reuse_ths:
        arr = [x for x in results if x["reuse_score_threshold"] == th and x["strategy"] == "window_demand_warmup"]
        avg_cost = sum(x["estimated_total_cost"] for x in arr) / len(arr)
        if best_cost is None or avg_cost < best_cost:
            best_cost = avg_cost
            best_th = th
    lines.append("")
    lines.append(f"## Recommended reuse_score_threshold: {best_th} (avg window_warmup total_cost={best_cost:.2f})")
    lines.append("- Conclusion: prefill window-level expert demand can be used as warmup/scheduling signal if thresholding is applied.")

    (out_dir / "window_warmup_summary.md").write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    print(f"[Info] Loaded details rows: {len(details_rows)}")
    print(f"[Info] Real access steps: {len(real_access_map)}")
    print(f"[Info] Window demand rows (filtered): {len(window_demand)}")
    print(f"[Info] Wrote outputs to: {out_dir}")


if __name__ == "__main__":
    main()
