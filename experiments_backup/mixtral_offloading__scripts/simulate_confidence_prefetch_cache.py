#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

CacheKey = Tuple[int, int]  # (layer_idx, expert_idx)
StepKey = Tuple[str, int, int]  # (prompt_id, token_idx, layer_idx)


class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self._od: OrderedDict[CacheKey, None] = OrderedDict()

    def contains(self, k: CacheKey) -> bool:
        return k in self._od

    def touch(self, k: CacheKey) -> None:
        if k in self._od:
            self._od.move_to_end(k, last=True)

    def insert(self, k: CacheKey) -> Optional[CacheKey]:
        if k in self._od:
            self._od.move_to_end(k, last=True)
            return None
        ev = None
        if len(self._od) >= self.capacity:
            ev, _ = self._od.popitem(last=False)
        self._od[k] = None
        return ev


class PrefetchReq:
    __slots__ = (
        "req_id",
        "request_step",
        "ready_step",
        "target_layer",
        "expert_id",
        "confidence",
        "priority",
        "source_layer",
        "distance",
    )

    def __init__(
        self,
        req_id: int,
        request_step: int,
        ready_step: int,
        target_layer: int,
        expert_id: int,
        confidence: float,
        priority: float,
        source_layer: int,
        distance: int,
    ):
        self.req_id = req_id
        self.request_step = request_step
        self.ready_step = ready_step
        self.target_layer = target_layer
        self.expert_id = expert_id
        self.confidence = confidence
        self.priority = priority
        self.source_layer = source_layer
        self.distance = distance


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bandwidth-aware + overlap-aware prefetch/cache simulation")
    p.add_argument("--details-jsonl", default="/root/autodl-tmp/eval_bce_with_future_router_probs/prefill_predictor_details.jsonl")
    p.add_argument("--output-dir", default="/root/autodl-tmp/confidence_prefetch_sim_v2")
    p.add_argument("--cache-capacity-list", default="8,16,32,64")
    p.add_argument("--confidence-threshold-list", default="0.0,0.5,0.7")
    p.add_argument("--exclude-final-layer", action="store_true")
    p.add_argument("--prefetch-budget-per-step", type=int, default=2)

    p.add_argument("--transfer-latency-steps-list", default="1,2")
    p.add_argument("--prefetch-bandwidth-per-step-list", default="1,2")
    p.add_argument("--compute-window-steps", type=int, default=1)
    p.add_argument("--use-distance-as-window", action="store_true")
    p.add_argument("--max-prefetch-queue-size", type=int, default=128)

    p.add_argument("--load-cost", type=float, default=1.0)
    p.add_argument("--hit-cost", type=float, default=0.0)
    p.add_argument("--late-prefetch-penalty", type=float, default=0.5)
    p.add_argument("--bandwidth-waste-cost-list", default="0.0,0.1,0.2,0.5,1.0")
    return p.parse_args()


def _parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_float_list(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def _quantile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    arr = sorted(values)
    k = max(0, min(len(arr) - 1, math.ceil(q * len(arr)) - 1))
    return float(arr[k])


def _load_rows(path: Path) -> List[Dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    rows.sort(key=lambda r: (r["prompt_id"], int(r["token_idx"]), int(r["source_layer"]), int(r["distance"])))
    return rows


def _build_timeline(rows: List[Dict], exclude_final_layer: bool) -> Tuple[List[StepKey], Dict[StepKey, List[Dict]], Dict[StepKey, List[int]]]:
    source_events: Dict[StepKey, List[Dict]] = defaultdict(list)
    demand_map: Dict[StepKey, List[int]] = {}

    for r in rows:
        prompt = str(r["prompt_id"])
        tok = int(r["token_idx"])
        src = int(r["source_layer"])
        tgt = int(r["target_layer"])
        if exclude_final_layer and tgt == 31:
            continue

        sk = (prompt, tok, src)
        tk = (prompt, tok, tgt)
        source_events[sk].append(r)

        real_top2 = [int(r["real_top2"][0]), int(r["real_top2"][1])]
        if tk not in demand_map:
            demand_map[tk] = real_top2
        else:
            # same target may appear from distance=1 and distance=2 rows; keep one real access.
            pass

    all_steps = sorted(set(source_events.keys()) | set(demand_map.keys()), key=lambda x: (x[0], x[1], x[2]))
    return all_steps, source_events, demand_map


def _prefetch_strategy_candidates(
    strategy: str,
    row: Dict,
    confidence_threshold: Optional[float],
    prefetch_budget_per_step: int,
) -> List[Tuple[int, float]]:
    if strategy == "no_prefetch_lru":
        return []
    if strategy == "oracle_prefetch":
        experts = [int(row["real_top2"][0]), int(row["real_top2"][1])]
        conf = 1.0
    else:
        if confidence_threshold is None:
            return []
        conf = float(row.get("confidence_sum_top2", 0.0))
        if conf < confidence_threshold:
            return []
        if strategy == "predictor_prefetch_exclude_final_layer" and int(row["target_layer"]) == 31:
            return []
        experts = [int(row["pred_top2"][0]), int(row["pred_top2"][1])]

    out = []
    for e in experts[: max(0, prefetch_budget_per_step)]:
        out.append((e, conf))
    return out


def _add_req_with_priority_cap(
    req: PrefetchReq,
    pending: Dict[int, PrefetchReq],
    pending_by_key: Dict[CacheKey, int],
    max_queue: int,
) -> bool:
    k = (req.target_layer, req.expert_id)
    if k in pending_by_key:
        return False

    if len(pending) < max_queue:
        pending[req.req_id] = req
        pending_by_key[k] = req.req_id
        return True

    # queue full: keep high priority requests.
    # drop min priority; tie-break by newest dropped first.
    min_id = None
    min_tuple = None
    for rid, r in pending.items():
        t = (r.priority, r.request_step, rid)
        if min_tuple is None or t < min_tuple:
            min_tuple = t
            min_id = rid
    if min_id is None:
        return False

    old = pending[min_id]
    if req.priority <= old.priority:
        return False

    del pending[min_id]
    del pending_by_key[(old.target_layer, old.expert_id)]
    pending[req.req_id] = req
    pending_by_key[k] = req.req_id
    return True


def run_simulation(
    rows: List[Dict],
    strategy: str,
    cache_capacity: int,
    confidence_threshold: Optional[float],
    prefetch_budget_per_step: int,
    transfer_latency_steps: int,
    prefetch_bandwidth_per_step: int,
    compute_window_steps: int,
    use_distance_as_window: bool,
    max_prefetch_queue_size: int,
    load_cost: float,
    hit_cost: float,
    late_prefetch_penalty: float,
    bandwidth_waste_cost: float,
    exclude_final_layer_eval: bool,
) -> Dict:
    steps, source_events, demand_map = _build_timeline(rows, exclude_final_layer_eval)
    step_index = {k: i for i, k in enumerate(steps)}

    cache = LRUCache(cache_capacity)
    pending: Dict[int, PrefetchReq] = {}
    pending_by_key: Dict[CacheKey, int] = {}

    # completed prefetches waiting for first demand use (for useful/waste stats)
    prefetched_unused: Dict[CacheKey, int] = defaultdict(int)

    req_id_seq = 0

    total_expert_accesses = 0
    cache_hits = 0
    demand_loads = 0
    prefetch_loads = 0
    useful_prefetches = 0
    wasted_prefetches = 0
    dropped_prefetches = 0
    late_prefetch_misses = 0
    prefetch_caused_evictions = 0
    evictions = 0

    step_costs: List[float] = []

    for sidx, sk in enumerate(steps):
        demand_miss_this = 0
        late_this = 0
        wasted_this = 0

        # 0) complete ready transfers under bandwidth cap
        ready = [r for r in pending.values() if r.ready_step <= sidx]
        ready.sort(key=lambda r: (-r.priority, r.ready_step, r.request_step, r.req_id))
        to_complete = ready[: max(0, prefetch_bandwidth_per_step)]
        for r in to_complete:
            rid = r.req_id
            k = (r.target_layer, r.expert_id)
            if rid not in pending:
                continue
            del pending[rid]
            pending_by_key.pop(k, None)

            prefetch_loads += 1
            if cache.contains(k):
                # completed transfer but already resident => waste.
                wasted_prefetches += 1
                wasted_this += 1
                continue

            ev = cache.insert(k)
            prefetched_unused[k] += 1
            if ev is not None:
                evictions += 1
                prefetch_caused_evictions += 1
                # evicting unused prefetched entry makes it wasted
                if prefetched_unused.get(ev, 0) > 0:
                    wasted_prefetches += prefetched_unused[ev]
                    wasted_this += prefetched_unused[ev]
                    del prefetched_unused[ev]

        # 1) source-phase prefetch requests
        for row in source_events.get(sk, []):
            req_step = sidx
            dist = int(row["distance"])
            tgt = int(row["target_layer"])
            src = int(row["source_layer"])
            window = dist if use_distance_as_window else compute_window_steps
            eff_wait = max(0, transfer_latency_steps - max(0, int(window)))
            ready_step = req_step + eff_wait

            for exp, conf in _prefetch_strategy_candidates(strategy, row, confidence_threshold, prefetch_budget_per_step):
                k = (tgt, exp)
                if cache.contains(k):
                    cache.touch(k)
                    continue
                if k in pending_by_key:
                    continue

                req = PrefetchReq(
                    req_id=req_id_seq,
                    request_step=req_step,
                    ready_step=ready_step,
                    target_layer=tgt,
                    expert_id=exp,
                    confidence=conf,
                    priority=1.0 if strategy == "oracle_prefetch" else conf,
                    source_layer=src,
                    distance=dist,
                )
                req_id_seq += 1
                ok = _add_req_with_priority_cap(req, pending, pending_by_key, max_prefetch_queue_size)
                if not ok:
                    dropped_prefetches += 1

        # 2) demand-phase real accesses (unique target-layer access)
        real = demand_map.get(sk)
        if real is not None:
            for exp in real:
                k = (sk[2], int(exp))
                total_expert_accesses += 1
                if cache.contains(k):
                    cache_hits += 1
                    cache.touch(k)
                    if prefetched_unused.get(k, 0) > 0:
                        useful_prefetches += 1
                        prefetched_unused[k] -= 1
                        if prefetched_unused[k] <= 0:
                            del prefetched_unused[k]
                else:
                    # miss. if pending exists but not ready, it is a late prefetch miss.
                    if k in pending_by_key:
                        late_prefetch_misses += 1
                        late_this += 1
                    demand_loads += 1
                    demand_miss_this += 1
                    ev = cache.insert(k)
                    if ev is not None:
                        evictions += 1
                        if prefetched_unused.get(ev, 0) > 0:
                            wasted_prefetches += prefetched_unused[ev]
                            wasted_this += prefetched_unused[ev]
                            del prefetched_unused[ev]

        # 3) critical path cost for this step
        hit_count_this = 0
        if real is not None:
            hit_count_this = 2 - demand_miss_this
        step_cost = (
            demand_miss_this * load_cost
            + late_this * late_prefetch_penalty
            + wasted_this * bandwidth_waste_cost
            + hit_count_this * hit_cost
        )
        step_costs.append(step_cost)

    # end-of-run: completed-but-never-used prefetched entries are wasted
    tail_wasted = sum(prefetched_unused.values())
    wasted_prefetches += tail_wasted

    total_loads = demand_loads + prefetch_loads
    estimated_total_cost = float(sum(step_costs) + tail_wasted * bandwidth_waste_cost)

    return {
        "strategy": strategy,
        "cache_capacity": cache_capacity,
        "confidence_threshold": confidence_threshold,
        "prefetch_bandwidth_per_step": prefetch_bandwidth_per_step,
        "transfer_latency_steps": transfer_latency_steps,
        "compute_window_steps": compute_window_steps,
        "use_distance_as_window": use_distance_as_window,
        "max_prefetch_queue_size": max_prefetch_queue_size,
        "bandwidth_waste_cost": bandwidth_waste_cost,
        "exclude_final_layer_eval": exclude_final_layer_eval,
        "cache_hit_rate": cache_hits / max(total_expert_accesses, 1),
        "demand_loads": demand_loads,
        "prefetch_loads": prefetch_loads,
        "total_loads": total_loads,
        "total_expert_accesses": total_expert_accesses,
        "useful_prefetches": useful_prefetches,
        "wasted_prefetches": wasted_prefetches,
        "wasted_prefetch_ratio": wasted_prefetches / max(prefetch_loads, 1),
        "dropped_prefetches": dropped_prefetches,
        "late_prefetch_misses": late_prefetch_misses,
        "prefetch_caused_evictions": prefetch_caused_evictions,
        "evictions": evictions,
        "estimated_total_cost": estimated_total_cost,
        "estimated_avg_step_cost": estimated_total_cost / max(len(step_costs), 1),
        "estimated_p50_step_cost": _quantile(step_costs, 0.50),
        "estimated_p95_step_cost": _quantile(step_costs, 0.95),
        "estimated_p99_step_cost": _quantile(step_costs, 0.99),
    }


def _write_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    # keep required metrics first; append any extra keys deterministically.
    head = [
        "strategy",
        "cache_capacity",
        "confidence_threshold",
        "prefetch_bandwidth_per_step",
        "transfer_latency_steps",
        "bandwidth_waste_cost",
        "cache_hit_rate",
        "demand_loads",
        "prefetch_loads",
        "total_loads",
        "useful_prefetches",
        "wasted_prefetches",
        "wasted_prefetch_ratio",
        "dropped_prefetches",
        "late_prefetch_misses",
        "prefetch_caused_evictions",
        "evictions",
        "estimated_total_cost",
        "estimated_avg_step_cost",
        "estimated_p50_step_cost",
        "estimated_p95_step_cost",
        "estimated_p99_step_cost",
    ]
    all_keys = sorted({k for r in rows for k in r.keys()})
    fields = head + [k for k in all_keys if k not in set(head)]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _pick_best(rows: List[Dict], waste_cost: float) -> Dict[str, Dict]:
    out = {}
    for cap in sorted({int(r["cache_capacity"]) for r in rows}):
        cand = [r for r in rows if float(r["bandwidth_waste_cost"]) == waste_cost and int(r["cache_capacity"]) == cap]
        if not cand:
            continue
        best = min(cand, key=lambda x: float(x["estimated_total_cost"]))
        out[str(cap)] = best
    return out


def main() -> None:
    args = parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = _load_rows(Path(args.details_jsonl))

    capacities = _parse_int_list(args.cache_capacity_list)
    thresholds = _parse_float_list(args.confidence_threshold_list)
    bw_list = _parse_int_list(args.prefetch_bandwidth_per_step_list)
    lat_list = _parse_int_list(args.transfer_latency_steps_list)
    waste_cost_list = _parse_float_list(args.bandwidth_waste_cost_list)

    strategies = [
        ("no_prefetch_lru", None),
        ("oracle_prefetch", 0.0),
        ("predictor_prefetch_threshold_0.0", 0.0),
        ("predictor_prefetch_threshold_0.5", 0.5),
        ("predictor_prefetch_threshold_0.7", 0.7),
        ("predictor_prefetch_exclude_final_layer", 0.5),
    ]

    # keep only thresholds user requested for predictor threshold strategies
    thr_set = {round(x, 6) for x in thresholds}
    filtered_strategies = []
    for s, t in strategies:
        if s.startswith("predictor_prefetch_threshold_") and t is not None and round(t, 6) not in thr_set:
            continue
        filtered_strategies.append((s, t))

    results: List[Dict] = []
    for cap in capacities:
        for bw in bw_list:
            for lat in lat_list:
                for wc in waste_cost_list:
                    for strategy, thr in filtered_strategies:
                        r = run_simulation(
                            rows=rows,
                            strategy=strategy,
                            cache_capacity=cap,
                            confidence_threshold=thr,
                            prefetch_budget_per_step=args.prefetch_budget_per_step,
                            transfer_latency_steps=lat,
                            prefetch_bandwidth_per_step=bw,
                            compute_window_steps=args.compute_window_steps,
                            use_distance_as_window=args.use_distance_as_window,
                            max_prefetch_queue_size=args.max_prefetch_queue_size,
                            load_cost=args.load_cost,
                            hit_cost=args.hit_cost,
                            late_prefetch_penalty=args.late_prefetch_penalty,
                            bandwidth_waste_cost=wc,
                            exclude_final_layer_eval=args.exclude_final_layer,
                        )
                        results.append(r)

    (out_dir / "prefetch_sim_v2_results.json").write_text(
        json.dumps(results, ensure_ascii=True, indent=2) + "\n", encoding="utf-8"
    )
    _write_csv(out_dir / "prefetch_sim_v2_results.csv", results)

    # Summary for requested questions
    md: List[str] = []
    md.append("# Prefetch Simulator V2 Summary")

    # 1) waste=0 threshold best
    md.append("\n## 1) bandwidth_waste_cost=0.0 best threshold")
    for cap, best in _pick_best(results, 0.0).items():
        md.append(
            f"- cap={cap}: best={best['strategy']}, total_cost={best['estimated_total_cost']:.2f}, "
            f"demand_loads={best['demand_loads']}, late_prefetch_misses={best['late_prefetch_misses']}"
        )

    # 2) waste=0.5 / 1.0 best threshold
    md.append("\n## 2) bandwidth_waste_cost=0.5 / 1.0 best threshold")
    for wc in [0.5, 1.0]:
        md.append(f"### waste_cost={wc}")
        for cap, best in _pick_best(results, wc).items():
            md.append(
                f"- cap={cap}: best={best['strategy']}, total_cost={best['estimated_total_cost']:.2f}, "
                f"wasted_prefetches={best['wasted_prefetches']}"
            )

    # helper: aggregate by strategy for a waste cost
    def agg(strategy_prefix: str, waste: float) -> Dict[str, float]:
        arr = [r for r in results if float(r["bandwidth_waste_cost"]) == waste and str(r["strategy"]).startswith(strategy_prefix)]
        if not arr:
            return {}
        keys = [
            "estimated_total_cost", "demand_loads", "wasted_prefetches",
            "late_prefetch_misses", "cache_hit_rate", "estimated_p99_step_cost"
        ]
        out = {}
        for k in keys:
            out[k] = sum(float(x[k]) for x in arr) / len(arr)
        return out

    # 3) filtering under high pressure
    md.append("\n## 3) confidence filtering value under high bandwidth pressure")
    for wc in [0.5, 1.0]:
        a0 = agg("predictor_prefetch_threshold_0.0", wc)
        a5 = agg("predictor_prefetch_threshold_0.5", wc)
        a7 = agg("predictor_prefetch_threshold_0.7", wc)
        if a0 and a5 and a7:
            md.append(
                f"- waste_cost={wc}: avg_total_cost thr0.0={a0['estimated_total_cost']:.2f}, "
                f"thr0.5={a5['estimated_total_cost']:.2f}, thr0.7={a7['estimated_total_cost']:.2f}; "
                f"avg_wasted_prefetches thr0.0={a0['wasted_prefetches']:.1f}, thr0.5={a5['wasted_prefetches']:.1f}, thr0.7={a7['wasted_prefetches']:.1f}"
            )

    # 4) balance of thr0.5
    md.append("\n## 4) threshold=0.5 balance")
    a0 = agg("predictor_prefetch_threshold_0.0", 0.5)
    a5 = agg("predictor_prefetch_threshold_0.5", 0.5)
    a7 = agg("predictor_prefetch_threshold_0.7", 0.5)
    if a0 and a5 and a7:
        md.append(
            f"- waste_cost=0.5: demand_loads thr0.0={a0['demand_loads']:.1f}, thr0.5={a5['demand_loads']:.1f}, thr0.7={a7['demand_loads']:.1f}; "
            f"wasted_prefetches thr0.0={a0['wasted_prefetches']:.1f}, thr0.5={a5['wasted_prefetches']:.1f}, thr0.7={a7['wasted_prefetches']:.1f}."
        )

    # 5) latency 1 vs 2 for predictor
    md.append("\n## 5) transfer_latency 1 vs 2")
    for lat in [1, 2]:
        arr = [r for r in results if int(r["transfer_latency_steps"]) == lat and r["strategy"] == "predictor_prefetch_threshold_0.5" and float(r["bandwidth_waste_cost"]) == 0.0]
        if arr:
            md.append(
                f"- latency={lat}: avg_late_prefetch_misses={sum(float(x['late_prefetch_misses']) for x in arr)/len(arr):.1f}, "
                f"avg_demand_loads={sum(float(x['demand_loads']) for x in arr)/len(arr):.1f}, "
                f"avg_hit_rate={sum(float(x['cache_hit_rate']) for x in arr)/len(arr):.4f}"
            )

    # 6) predictor vs oracle gap decomposition hints
    md.append("\n## 6) predictor vs oracle gap")
    for wc in [0.0, 0.5]:
        po = agg("oracle_prefetch", wc)
        pp = agg("predictor_prefetch_threshold_0.5", wc)
        if po and pp:
            md.append(
                f"- waste_cost={wc}: oracle demand_loads={po['demand_loads']:.1f} vs predictor0.5={pp['demand_loads']:.1f}; "
                f"oracle late_misses={po['late_prefetch_misses']:.1f} vs predictor0.5={pp['late_prefetch_misses']:.1f}; "
                f"oracle hit_rate={po['cache_hit_rate']:.4f} vs predictor0.5={pp['cache_hit_rate']:.4f}."
            )

    # 7) exclude final layer
    md.append("\n## 7) exclude_final_layer policy")
    for wc in [0.0, 0.5, 1.0]:
        ex = agg("predictor_prefetch_exclude_final_layer", wc)
        p5 = agg("predictor_prefetch_threshold_0.5", wc)
        if ex and p5:
            md.append(
                f"- waste_cost={wc}: exclude_final p99={ex['estimated_p99_step_cost']:.4f} vs thr0.5={p5['estimated_p99_step_cost']:.4f}, "
                f"wasted={ex['wasted_prefetches']:.1f} vs {p5['wasted_prefetches']:.1f}, "
                f"demand_loads={ex['demand_loads']:.1f} vs {p5['demand_loads']:.1f}"
            )

    (out_dir / "prefetch_sim_v2_summary.md").write_text("\n".join(md).strip() + "\n", encoding="utf-8")

    print(f"[Info] Loaded rows: {len(rows)}")
    print(f"[Info] Results: {len(results)}")
    print(f"[Info] Wrote outputs to: {out_dir}")


if __name__ == "__main__":
    main()
