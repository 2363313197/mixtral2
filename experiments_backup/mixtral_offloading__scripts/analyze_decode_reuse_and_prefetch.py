#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple


CacheKey = Tuple[int, int]  # (target_layer, expert)
LayerStep = Tuple[int, int]  # (decode_step_idx, target_layer)


class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.od: OrderedDict[CacheKey, None] = OrderedDict()

    def contains(self, k: CacheKey) -> bool:
        return k in self.od

    def touch(self, k: CacheKey) -> None:
        if k in self.od:
            self.od.move_to_end(k, last=True)

    def insert(self, k: CacheKey) -> CacheKey | None:
        if k in self.od:
            self.od.move_to_end(k, last=True)
            return None
        if len(self.od) < self.capacity:
            self.od[k] = None
            return None
        ev, _ = self.od.popitem(last=False)
        self.od[k] = None
        return ev


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze decode reuse and prefetch effectiveness")
    p.add_argument("--details-jsonl", default="/root/autodl-tmp/eval_decode_predictor_bce/decode_predictor_details.jsonl")
    p.add_argument("--output-dir", default="/root/autodl-tmp/decode_reuse_analysis")
    p.add_argument("--cache-capacity", type=int, default=32)
    return p.parse_args()


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def _load_rows(path: Path) -> List[Dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _build_maps(rows: List[Dict]):
    # score map for decode prediction
    score_map: Dict[LayerStep, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
    # real expert accesses
    real_map: Dict[LayerStep, Set[int]] = defaultdict(set)
    # track source distance for each predicted expert in layer-step
    dist_map: Dict[LayerStep, Dict[int, int]] = defaultdict(dict)

    for r in rows:
        step = int(r["decode_step_idx"])
        layer = int(r["target_layer"])
        dist = int(r["distance"])
        ls = (step, layer)
        e1, e2 = int(r["pred_top2"][0]), int(r["pred_top2"][1])
        s1, s2 = float(r["confidence_top1"]), float(r["confidence_top2"])
        if s1 > score_map[ls][e1]:
            score_map[ls][e1] = s1
            dist_map[ls][e1] = dist
        if s2 > score_map[ls][e2]:
            score_map[ls][e2] = s2
            dist_map[ls][e2] = dist

        real_map[ls].update([int(r["real_top2"][0]), int(r["real_top2"][1])])

    steps = sorted(real_map.keys(), key=lambda x: (x[0], x[1]))
    return score_map, real_map, dist_map, steps


def analyze_reuse(real_map: Dict[LayerStep, Set[int]], steps: List[LayerStep]):
    # per decode step set of keys
    step_keys: Dict[int, Set[CacheKey]] = defaultdict(set)
    layer_counts: Dict[int, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
    occurrences: Dict[CacheKey, List[int]] = defaultdict(list)

    for (step, layer), experts in real_map.items():
        for e in experts:
            k = (layer, e)
            step_keys[step].add(k)
            layer_counts[layer][e] += 1
            occurrences[k].append(step)

    decode_steps = sorted(step_keys.keys())
    total_keys = 0
    step_reuse_hits = 0
    window_hits = {2: 0, 4: 0, 8: 0}

    for i, s in enumerate(decode_steps):
        cur = step_keys[s]
        total_keys += len(cur)
        prev = step_keys[decode_steps[i - 1]] if i > 0 else set()
        step_reuse_hits += len(cur & prev)
        for w in [2, 4, 8]:
            hist = set()
            for j in range(max(0, i - w), i):
                hist |= step_keys[decode_steps[j]]
            window_hits[w] += len(cur & hist)

    # per-layer reuse: seen before in same layer across prior decode steps
    seen_by_layer: Dict[int, Set[int]] = defaultdict(set)
    per_layer_hits = defaultdict(int)
    per_layer_total = defaultdict(int)
    for s in decode_steps:
        # fold all layer accesses at step s
        per_step_layer = defaultdict(set)
        for (step, layer), experts in real_map.items():
            if step == s:
                per_step_layer[layer] |= set(experts)
        for layer, exs in per_step_layer.items():
            per_layer_total[layer] += len(exs)
            per_layer_hits[layer] += len(exs & seen_by_layer[layer])
            seen_by_layer[layer] |= exs

    # avg reuse distance
    dists = []
    for _, arr in occurrences.items():
        arr = sorted(arr)
        for i in range(1, len(arr)):
            dists.append(arr[i] - arr[i - 1])

    summary = {
        "num_decode_steps": len(decode_steps),
        "total_real_keys": total_keys,
        "step_to_step_reuse_rate": _safe_div(step_reuse_hits, total_keys),
        "window_reuse_rate_w2": _safe_div(window_hits[2], total_keys),
        "window_reuse_rate_w4": _safe_div(window_hits[4], total_keys),
        "window_reuse_rate_w8": _safe_div(window_hits[8], total_keys),
        "avg_reuse_distance": _safe_div(sum(dists), len(dists)),
    }

    per_layer_rows = []
    for layer in sorted(layer_counts.keys()):
        cnts = layer_counts[layer]
        total = sum(cnts.values())
        per_layer_rows.append(
            {
                "target_layer": layer,
                "per_layer_reuse_rate": _safe_div(per_layer_hits[layer], per_layer_total[layer]),
                "num_unique_experts_used": len([x for x in cnts.values() if x > 0]),
                "expert_popularity_distribution": [cnts.get(i, 0) for i in range(8)],
                "total_accesses": total,
            }
        )
    return summary, per_layer_rows, step_keys


def baseline_debug_trace(real_map: Dict[LayerStep, Set[int]], steps: List[LayerStep], cap: int, out_jsonl: Path):
    cache = LRUCache(cap)
    first_20_steps = sorted({s for s, _ in steps})[:20]
    keep_steps = set(first_20_steps)
    traces = []
    by_decode_step = defaultdict(list)
    for ls in steps:
        by_decode_step[ls[0]].append(ls)

    for ds in sorted(by_decode_step.keys()):
        before_keys = list(cache.od.keys())
        layer_entries = []
        for (_, layer) in sorted(by_decode_step[ds], key=lambda x: x[1]):
            accesses = sorted(real_map[(ds, layer)])
            per_acc = []
            for e in accesses:
                k = (layer, e)
                hit = cache.contains(k)
                if hit:
                    cache.touch(k)
                else:
                    cache.insert(k)
                per_acc.append({"key": [layer, e], "hit": hit})
            layer_entries.append({"target_layer": layer, "real_keys": [[layer, e] for e in accesses], "accesses": per_acc})
        after_keys = list(cache.od.keys())
        if ds in keep_steps:
            traces.append(
                {
                    "decode_step_idx": ds,
                    "cache_size_before": len(before_keys),
                    "cache_size_after": len(after_keys),
                    "cache_keys_before": [list(x) for x in before_keys],
                    "cache_keys_after": [list(x) for x in after_keys],
                    "layer_entries": layer_entries,
                }
            )

    with out_jsonl.open("w", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps(t, ensure_ascii=True) + "\n")


def analyze_prefetch_effectiveness(
    score_map: Dict[LayerStep, Dict[int, float]],
    real_map: Dict[LayerStep, Set[int]],
    dist_map: Dict[LayerStep, Dict[int, int]],
    steps: List[LayerStep],
    cap: int,
):
    def run(prefetch_k: int):
        cache = LRUCache(cap)
        prefetched_unused: Dict[CacheKey, int] = defaultdict(int)
        useful = wasted = prefetch_loads = demand_loads = already_in_cache = 0
        useful_d1 = useful_d2 = 0
        wasted_evicted = wasted_tail = 0
        demand_by_step = []
        candidate_size = []

        for ls in steps:
            layer = ls[1]
            ranked = sorted(score_map.get(ls, {}).items(), key=lambda x: (-x[1], x[0]))
            cands = [e for e, _ in ranked[:prefetch_k]]
            candidate_size.append(len(cands))
            # prefetch
            for e in cands:
                k = (layer, e)
                if cache.contains(k):
                    already_in_cache += 1
                    cache.touch(k)
                    continue
                ev = cache.insert(k)
                prefetch_loads += 1
                if ev is not None and prefetched_unused.get(ev, 0) > 0:
                    wasted += prefetched_unused[ev]
                    wasted_evicted += prefetched_unused[ev]
                    del prefetched_unused[ev]
                prefetched_unused[k] += 1

            # real demand
            miss_this = 0
            for e in sorted(real_map.get(ls, set())):
                k = (layer, e)
                if cache.contains(k):
                    cache.touch(k)
                    if prefetched_unused.get(k, 0) > 0:
                        useful += 1
                        dd = dist_map.get(ls, {}).get(e, 1)
                        if dd == 1:
                            useful_d1 += 1
                        else:
                            useful_d2 += 1
                        prefetched_unused[k] -= 1
                        if prefetched_unused[k] <= 0:
                            del prefetched_unused[k]
                else:
                    demand_loads += 1
                    miss_this += 1
                    ev = cache.insert(k)
                    if ev is not None and prefetched_unused.get(ev, 0) > 0:
                        wasted += prefetched_unused[ev]
                        wasted_evicted += prefetched_unused[ev]
                        del prefetched_unused[ev]
            demand_by_step.append(miss_this)

        wasted_tail = sum(prefetched_unused.values())
        wasted += wasted_tail
        return {
            "prefetch_k": prefetch_k,
            "prefetch_loads": prefetch_loads,
            "demand_loads": demand_loads,
            "useful_prefetches": useful,
            "useful_prefetches_distance1": useful_d1,
            "useful_prefetches_distance2": useful_d2,
            "wasted_prefetches": wasted,
            "wasted_prefetches_evicted_before_use": wasted_evicted,
            "wasted_prefetches_tail_never_used": wasted_tail,
            "prefetch_already_in_cache_count": already_in_cache,
            "wasted_prefetch_ratio": _safe_div(wasted, prefetch_loads),
            "avg_prefetch_candidate_size": _safe_div(sum(candidate_size), len(candidate_size)),
            "avg_demand_loads_per_layer_step": _safe_div(sum(demand_by_step), len(demand_by_step)),
        }

    r1 = run(1)
    r2 = run(2)
    reduction = _safe_div(r1["demand_loads"] - r2["demand_loads"], max(r1["demand_loads"], 1))
    return {
        "prefetch1": r1,
        "prefetch2": r2,
        "prefetch_candidate_size_vs_demand_load_reduction": {
            "demand_load_reduction_prefetch2_vs_prefetch1_ratio": reduction
        },
    }


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = _load_rows(Path(args.details_jsonl))
    score_map, real_map, dist_map, steps = _build_maps(rows)

    reuse_summary, per_layer_rows, step_keys = analyze_reuse(real_map, steps)
    (out_dir / "decode_reuse_summary.json").write_text(
        json.dumps({"summary": reuse_summary, "per_layer": per_layer_rows}, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    with (out_dir / "per_layer_reuse.csv").open("w", encoding="utf-8", newline="") as f:
        fields = ["target_layer", "per_layer_reuse_rate", "num_unique_experts_used", "expert_popularity_distribution", "total_accesses"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in per_layer_rows:
            w.writerow(r)

    baseline_trace_path = out_dir / "baseline_cache_debug_trace.jsonl"
    baseline_debug_trace(real_map, steps, args.cache_capacity, baseline_trace_path)

    prefetch_eff = analyze_prefetch_effectiveness(score_map, real_map, dist_map, steps, args.cache_capacity)
    (out_dir / "decode_prefetch_effectiveness.json").write_text(
        json.dumps(prefetch_eff, ensure_ascii=True, indent=2) + "\n", encoding="utf-8"
    )

    md = [
        "# Decode Reuse Summary",
        "",
        f"- step_to_step_reuse_rate: {reuse_summary['step_to_step_reuse_rate']:.6f}",
        f"- window_reuse_rate_w2: {reuse_summary['window_reuse_rate_w2']:.6f}",
        f"- window_reuse_rate_w4: {reuse_summary['window_reuse_rate_w4']:.6f}",
        f"- window_reuse_rate_w8: {reuse_summary['window_reuse_rate_w8']:.6f}",
        f"- avg_reuse_distance: {reuse_summary['avg_reuse_distance']:.6f}",
        "",
        "## Prefetch Effectiveness",
        f"- prefetch1 useful/wasted: {prefetch_eff['prefetch1']['useful_prefetches']} / {prefetch_eff['prefetch1']['wasted_prefetches']}",
        f"- prefetch2 useful/wasted: {prefetch_eff['prefetch2']['useful_prefetches']} / {prefetch_eff['prefetch2']['wasted_prefetches']}",
        f"- prefetch1 demand_loads: {prefetch_eff['prefetch1']['demand_loads']}",
        f"- prefetch2 demand_loads: {prefetch_eff['prefetch2']['demand_loads']}",
        f"- prefetch2_vs_prefetch1 demand_load_reduction_ratio: {prefetch_eff['prefetch_candidate_size_vs_demand_load_reduction']['demand_load_reduction_prefetch2_vs_prefetch1_ratio']:.6f}",
        f"- useful_prefetch distance split (prefetch2 d1/d2): {prefetch_eff['prefetch2']['useful_prefetches_distance1']} / {prefetch_eff['prefetch2']['useful_prefetches_distance2']}",
        f"- prefetch already-in-cache counts (prefetch1/prefetch2): {prefetch_eff['prefetch1']['prefetch_already_in_cache_count']} / {prefetch_eff['prefetch2']['prefetch_already_in_cache_count']}",
        f"- wasted sources (prefetch2 evicted/tail): {prefetch_eff['prefetch2']['wasted_prefetches_evicted_before_use']} / {prefetch_eff['prefetch2']['wasted_prefetches_tail_never_used']}",
    ]
    (out_dir / "decode_reuse_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "decode_prefetch_effectiveness.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"[Info] Loaded rows: {len(rows)}")
    print(f"[Info] Wrote: {out_dir / 'decode_reuse_summary.json'}")
    print(f"[Info] Wrote: {out_dir / 'decode_reuse_summary.md'}")
    print(f"[Info] Wrote: {out_dir / 'per_layer_reuse.csv'}")
    print(f"[Info] Wrote: {out_dir / 'baseline_cache_debug_trace.jsonl'}")
    print(f"[Info] Wrote: {out_dir / 'decode_prefetch_effectiveness.json'}")
    print(f"[Info] Wrote: {out_dir / 'decode_prefetch_effectiveness.md'}")


if __name__ == "__main__":
    main()
