#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

CacheKey = Tuple[int, int]  # (target_layer, expert)
EventKey = Tuple[str, int, int]  # (prompt_id, decode_step_idx, target_layer)


class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.od: OrderedDict[CacheKey, None] = OrderedDict()

    def reset(self) -> None:
        self.od.clear()

    def contains(self, k: CacheKey) -> bool:
        return k in self.od

    def touch(self, k: CacheKey) -> None:
        if k in self.od:
            self.od.move_to_end(k, last=True)

    def insert(self, k: CacheKey, protected_now: Set[CacheKey] | None = None) -> Tuple[CacheKey | None, bool]:
        if k in self.od:
            self.od.move_to_end(k, last=True)
            return None, False
        if len(self.od) < self.capacity:
            self.od[k] = None
            return None, False

        protected_now = protected_now or set()
        protected_avoid = False
        evict_key = None
        if protected_now:
            for cand in list(self.od.keys()):
                if cand not in protected_now:
                    evict_key = cand
                    protected_avoid = True
                    break
        if evict_key is None:
            evict_key = next(iter(self.od.keys()))
        del self.od[evict_key]
        self.od[k] = None
        return evict_key, protected_avoid


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prompt-aware decode protected cache simulation")
    p.add_argument("--details-jsonl", default="/root/autodl-tmp/eval_decode_predictor_bce/decode_predictor_details.jsonl")
    p.add_argument("--output-dir", default="/root/autodl-tmp/decode_protected_cache_sim_promptaware")
    p.add_argument("--cache-capacity-list", default="8,16,32,64")
    p.add_argument("--prefetch-budget-per-step-list", default="0,1,2")
    p.add_argument("--cache-scope", default="per_prompt,global", help="comma separated: per_prompt,global")
    p.add_argument("--load-cost", type=float, default=1.0)
    p.add_argument("--prefetch-waste-cost", type=float, default=0.2)
    return p.parse_args()


def _parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_str_list(s: str) -> List[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def _q(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    a = sorted(values)
    i = max(0, min(len(a) - 1, math.ceil(q * len(a)) - 1))
    return float(a[i])


def _load_rows(path: Path) -> List[Dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _build_events(rows: List[Dict]):
    # aggregate predictions and real access per event key.
    score_map: Dict[EventKey, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
    dist_best: Dict[EventKey, Dict[int, int]] = defaultdict(dict)
    real_map: Dict[EventKey, Set[int]] = defaultdict(set)
    mismatch_warnings = 0

    for r in rows:
        pid = str(r["prompt_id"])
        ds = int(r["decode_step_idx"])
        layer = int(r["target_layer"])
        d = int(r["distance"])
        ek = (pid, ds, layer)

        # real access dedupe
        prev_real = set(real_map[ek])
        cur_real = {int(r["real_top2"][0]), int(r["real_top2"][1])}
        if prev_real and prev_real != cur_real:
            mismatch_warnings += 1
        real_map[ek] |= cur_real

        # expert scores from pred_top1/top2
        e1, e2 = int(r["pred_top2"][0]), int(r["pred_top2"][1])
        s1, s2 = float(r["confidence_top1"]), float(r["confidence_top2"])
        if s1 > score_map[ek][e1]:
            score_map[ek][e1] = s1
            dist_best[ek][e1] = d
        if s2 > score_map[ek][e2]:
            score_map[ek][e2] = s2
            dist_best[ek][e2] = d

    # order by prompt then decode step then layer
    events = sorted(real_map.keys(), key=lambda x: (x[0], x[1], x[2]))
    prompts = sorted({e[0] for e in events})
    return score_map, dist_best, real_map, events, prompts, mismatch_warnings


def _protected_for(strategy: str, ek: EventKey, score_map: Dict[EventKey, Dict[int, float]], real_map: Dict[EventKey, Set[int]]) -> List[int]:
    if strategy == "lru_baseline":
        return []
    if strategy == "oracle_protected":
        return sorted(real_map.get(ek, set()))

    ranked = sorted(score_map.get(ek, {}).items(), key=lambda x: (-x[1], x[0]))
    if strategy.startswith("protected_k1"):
        return [e for e, _ in ranked[:1]]
    if strategy.startswith("protected_k2"):
        return [e for e, _ in ranked[:2]]
    if strategy.startswith("protected_k3"):
        return [e for e, _ in ranked[:3]]
    return []


def _prefetch_for(strategy: str, protected: List[int]) -> List[int]:
    if strategy.endswith("prefetch1"):
        return protected[:1]
    if strategy.endswith("prefetch2"):
        return protected[:2]
    return []


def run_one(
    strategy: str,
    cap: int,
    prefetch_budget: int,
    cache_scope: str,
    score_map: Dict[EventKey, Dict[int, float]],
    dist_best: Dict[EventKey, Dict[int, int]],
    real_map: Dict[EventKey, Set[int]],
    events: List[EventKey],
    load_cost: float,
    prefetch_waste_cost: float,
):
    cache = LRUCache(cap)
    prefetched_unused: Dict[CacheKey, int] = defaultdict(int)

    total_real = cache_hits = demand_loads = prefetch_loads = evictions = 0
    protected_avoid = useful_pref = wasted_pref = 0
    useful_d1 = useful_d2 = 0
    step_costs: List[float] = []

    # diagnostics
    by_layer = defaultdict(lambda: {"accesses": 0, "hits": 0, "demand_loads": 0})
    by_step = defaultdict(lambda: {"accesses": 0, "hits": 0, "demand_loads": 0})

    current_prompt = None
    for ek in events:
        pid, ds, layer = ek
        if cache_scope == "per_prompt" and current_prompt is not None and pid != current_prompt:
            cache.reset()
            prefetched_unused.clear()
        current_prompt = pid

        protected_experts = _protected_for(strategy, ek, score_map, real_map)
        protected_keys = {(layer, e) for e in protected_experts}
        prefetch_candidates = _prefetch_for(strategy, protected_experts)[:prefetch_budget]

        miss_this = 0
        wasted_this = 0

        # prefetch before real access of same event
        for e in prefetch_candidates:
            ck = (layer, e)
            if cache.contains(ck):
                cache.touch(ck)
                continue
            ev, pa = cache.insert(ck, protected_keys if strategy != "lru_baseline" else None)
            prefetch_loads += 1
            if pa:
                protected_avoid += 1
            if ev is not None:
                evictions += 1
                if prefetched_unused.get(ev, 0) > 0:
                    wasted_pref += prefetched_unused[ev]
                    wasted_this += prefetched_unused[ev]
                    del prefetched_unused[ev]
            prefetched_unused[ck] += 1

        # real accesses (deduped)
        for e in sorted(real_map.get(ek, set())):
            ck = (layer, e)
            total_real += 1
            by_layer[layer]["accesses"] += 1
            by_step[(pid, ds)]["accesses"] += 1
            if cache.contains(ck):
                cache_hits += 1
                by_layer[layer]["hits"] += 1
                by_step[(pid, ds)]["hits"] += 1
                cache.touch(ck)
                if prefetched_unused.get(ck, 0) > 0:
                    useful_pref += 1
                    d = dist_best.get(ek, {}).get(e, 1)
                    if d == 1:
                        useful_d1 += 1
                    else:
                        useful_d2 += 1
                    prefetched_unused[ck] -= 1
                    if prefetched_unused[ck] <= 0:
                        del prefetched_unused[ck]
            else:
                demand_loads += 1
                miss_this += 1
                by_layer[layer]["demand_loads"] += 1
                by_step[(pid, ds)]["demand_loads"] += 1
                ev, pa = cache.insert(ck, protected_keys if strategy != "lru_baseline" else None)
                if pa:
                    protected_avoid += 1
                if ev is not None:
                    evictions += 1
                    if prefetched_unused.get(ev, 0) > 0:
                        wasted_pref += prefetched_unused[ev]
                        wasted_this += prefetched_unused[ev]
                        del prefetched_unused[ev]

        step_costs.append(miss_this * load_cost + wasted_this * prefetch_waste_cost)

    # tail waste
    tail = sum(prefetched_unused.values())
    wasted_pref += tail
    total_cost = sum(step_costs) + tail * prefetch_waste_cost

    overall = {
        "strategy": strategy,
        "cache_capacity": cap,
        "prefetch_budget_per_step": prefetch_budget,
        "cache_scope": cache_scope,
        "total_real_accesses": total_real,
        "cache_hit_rate": _safe_div(cache_hits, total_real),
        "demand_loads": demand_loads,
        "prefetch_loads": prefetch_loads,
        "total_loads": demand_loads + prefetch_loads,
        "evictions": evictions,
        "protected_eviction_avoided": protected_avoid,
        "useful_prefetches": useful_pref,
        "wasted_prefetches": wasted_pref,
        "wasted_prefetch_ratio": _safe_div(wasted_pref, prefetch_loads),
        "useful_prefetches_distance1": useful_d1,
        "useful_prefetches_distance2": useful_d2,
        "estimated_total_cost": total_cost,
        "estimated_avg_step_cost": total_cost / max(len(step_costs), 1),
        "estimated_p95_step_cost": _q(step_costs, 0.95),
        "estimated_p99_step_cost": _q(step_costs, 0.99),
    }

    # flatten by-layer/by-step
    by_layer_rows = []
    for layer, st in by_layer.items():
        by_layer_rows.append(
            {
                "strategy": strategy,
                "cache_capacity": cap,
                "prefetch_budget_per_step": prefetch_budget,
                "cache_scope": cache_scope,
                "target_layer": layer,
                "cache_hit_rate": _safe_div(st["hits"], st["accesses"]),
                "demand_loads": st["demand_loads"],
                "total_real_accesses": st["accesses"],
            }
        )

    by_step_rows = []
    for (pid, ds), st in by_step.items():
        bucket = "early" if ds < 21 else ("mid" if ds < 42 else "late")
        by_step_rows.append(
            {
                "strategy": strategy,
                "cache_capacity": cap,
                "prefetch_budget_per_step": prefetch_budget,
                "cache_scope": cache_scope,
                "prompt_id": pid,
                "decode_step_idx": ds,
                "step_bucket": bucket,
                "cache_hit_rate": _safe_div(st["hits"], st["accesses"]),
                "demand_loads": st["demand_loads"],
                "total_real_accesses": st["accesses"],
            }
        )

    return overall, by_layer_rows, by_step_rows


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = _load_rows(Path(args.details_jsonl))
    score_map, dist_best, real_map, events, prompts, mismatch_warnings = _build_events(rows)

    capacities = _parse_int_list(args.cache_capacity_list)
    budgets = _parse_int_list(args.prefetch_budget_per_step_list)
    scopes = _parse_str_list(args.cache_scope)

    strategies = [
        "lru_baseline",
        "protected_k1",
        "protected_k2",
        "protected_k3",
        "protected_k2_prefetch1",
        "protected_k2_prefetch2",
        "oracle_protected",
    ]

    results = []
    by_layer_rows = []
    by_step_rows = []

    # For debug trace, record baseline first-20 steps (prompt-aware)
    debug_path = out_dir / "debug_promptaware_trace.jsonl"
    with debug_path.open("w", encoding="utf-8") as fdbg:
        pass

    for scope in scopes:
        for cap in capacities:
            for b in budgets:
                for s in strategies:
                    pb = b if s in {"protected_k2_prefetch1", "protected_k2_prefetch2"} else 0
                    overall, bl, bs = run_one(
                        s, cap, pb, scope, score_map, dist_best, real_map, events, args.load_cost, args.prefetch_waste_cost
                    )
                    results.append(overall)
                    by_layer_rows.extend(bl)
                    by_step_rows.extend(bs)

    # add gains vs lru per (scope,cap,budget)
    base_idx = {(r["cache_scope"], r["cache_capacity"]): r for r in results if r["strategy"] == "lru_baseline"}
    for r in results:
        b = base_idx.get((r["cache_scope"], r["cache_capacity"]))
        if b is None:
            r["demand_load_reduction_vs_lru"] = 0.0
            r["cache_hit_rate_gain_vs_lru"] = 0.0
        else:
            r["demand_load_reduction_vs_lru"] = _safe_div(b["demand_loads"] - r["demand_loads"], max(b["demand_loads"], 1))
            r["cache_hit_rate_gain_vs_lru"] = r["cache_hit_rate"] - b["cache_hit_rate"]

    # write outputs
    (out_dir / "decode_protected_cache_promptaware_results.json").write_text(
        json.dumps(results, ensure_ascii=True, indent=2) + "\n", encoding="utf-8"
    )
    with (out_dir / "decode_protected_cache_promptaware_results.csv").open("w", encoding="utf-8", newline="") as f:
        fields = sorted({k for r in results for k in r.keys()})
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow(r)

    with (out_dir / "by_layer_decode_cache_promptaware_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        fields = sorted({k for r in by_layer_rows for k in r.keys()})
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in by_layer_rows:
            w.writerow(r)

    with (out_dir / "by_step_decode_cache_promptaware_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        fields = sorted({k for r in by_step_rows for k in r.keys()})
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in by_step_rows:
            w.writerow(r)

    # build debug trace (baseline per_prompt cap=32 first 20 events)
    cache = LRUCache(32)
    trace_rows = []
    current_prompt = None
    shown = 0
    for ek in events:
        pid, ds, layer = ek
        if current_prompt is not None and pid != current_prompt:
            cache.reset()
        current_prompt = pid
        before = list(cache.od.keys())
        accesses = []
        for e in sorted(real_map.get(ek, set())):
            ck = (layer, e)
            hit = cache.contains(ck)
            if hit:
                cache.touch(ck)
            else:
                cache.insert(ck)
            accesses.append({"key": [layer, e], "hit": hit})
        after = list(cache.od.keys())
        if shown < 20:
            trace_rows.append(
                {
                    "prompt_id": pid,
                    "decode_step_idx": ds,
                    "target_layer": layer,
                    "cache_size_before": len(before),
                    "cache_size_after": len(after),
                    "cache_keys_before": [list(x) for x in before],
                    "cache_keys_after": [list(x) for x in after],
                    "real_keys": [[layer, e] for e in sorted(real_map.get(ek, set()))],
                    "accesses": accesses,
                }
            )
            shown += 1
    with debug_path.open("w", encoding="utf-8") as fdbg:
        for r in trace_rows:
            fdbg.write(json.dumps(r, ensure_ascii=True) + "\n")

    # summary answers scaffold
    def pick(strategy: str, cap: int, scope: str, pb: int):
        for r in results:
            if r["strategy"] == strategy and r["cache_capacity"] == cap and r["cache_scope"] == scope and r["prefetch_budget_per_step"] == pb:
                return r
        return None

    lines = ["# Decode Protected Cache Prompt-aware Summary", ""]
    lines.append(f"- input_rows={len(rows)}, unique_events={len(events)}, unique_prompts={len(prompts)}, real_mismatch_warnings={mismatch_warnings}")
    for scope in scopes:
        lines.append("")
        lines.append(f"## cache_scope={scope}")
        for cap in capacities:
            b = pick("lru_baseline", cap, scope, 0)
            k1 = pick("protected_k1", cap, scope, 0)
            k2 = pick("protected_k2", cap, scope, 0)
            k3 = pick("protected_k3", cap, scope, 0)
            p1 = pick("protected_k2_prefetch1", cap, scope, 1 if 1 in budgets else 0)
            p2 = pick("protected_k2_prefetch2", cap, scope, 2 if 2 in budgets else 0)
            o = pick("oracle_protected", cap, scope, 0)
            if not all([b, k1, k2, k3, p1, p2, o]):
                continue
            lines.append(f"- cap={cap}: baseline hit={b['cache_hit_rate']:.4f}, demand={b['demand_loads']}; k1/k2/k3 demand={k1['demand_loads']}/{k2['demand_loads']}/{k3['demand_loads']}")
            lines.append(f"  prefetch1/2 demand={p1['demand_loads']}/{p2['demand_loads']}, p95={p1['estimated_p95_step_cost']:.2f}/{p2['estimated_p95_step_cost']:.2f}, p99={p1['estimated_p99_step_cost']:.2f}/{p2['estimated_p99_step_cost']:.2f}")
            lines.append(f"  useful_prefetch d1/d2 (pref2)={p2['useful_prefetches_distance1']}/{p2['useful_prefetches_distance2']}, oracle demand={o['demand_loads']}")

    # best non-oracle default
    non_oracle = [r for r in results if r["strategy"] != "oracle_protected"]
    best = min(non_oracle, key=lambda x: x["estimated_total_cost"])
    lines.append("")
    lines.append("## Recommended Default")
    lines.append(f"- strategy={best['strategy']}, scope={best['cache_scope']}, cap={best['cache_capacity']}, prefetch_budget={best['prefetch_budget_per_step']}")
    lines.append(f"- total_cost={best['estimated_total_cost']:.2f}, hit_rate={best['cache_hit_rate']:.4f}, demand_loads={best['demand_loads']}")

    (out_dir / "decode_protected_cache_promptaware_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[Info] Loaded rows: {len(rows)}")
    print(f"[Info] Unique prompt-aware events: {len(events)}")
    print(f"[Info] Prompt mismatch warnings: {mismatch_warnings}")
    print(f"[Info] Simulated configs: {len(results)}")
    print(f"[Info] Wrote outputs to: {out_dir}")


if __name__ == "__main__":
    main()
