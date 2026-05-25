#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional, Tuple, Any, Set

# NOTE:
# This simulator uses offline routing traces that may mix prefill and decode tokens.
# v2 fair-work keeps all strategies on identical atomic units; only execution order differs.
# adaptive_oracle_axis is an offline upper bound because candidate selection can inspect
# the candidate unit's true expert set.

ExpertKey = Tuple[int, int]  # (layer_id, expert_id)
TokenKey = Tuple[int, int]   # (step_id, token_position)
AtomicUnitKey = Tuple[int, int]  # (token_chunk_idx, layer_group_idx)


@dataclass
class Unit:
    unit_id: str
    strategy: str
    token_chunk_idx: int
    layer_group_idx: int
    tokens_in_unit: List[TokenKey]
    layers_in_unit: List[int]
    expert_keys_raw: List[ExpertKey]
    expert_keys_unique: List[ExpertKey]


@dataclass
class CostParams:
    dense_cost_per_token: float = 1.0
    expert_compute_cost_per_access: float = 1.0
    expert_load_cost: float = 10.0
    cache_hit_cost: float = 0.1
    tbt_budget: float = 100.0


@dataclass
class UnitEval:
    num_tokens_in_unit: float
    num_expert_accesses_raw: float
    num_distinct_experts_in_unit: float
    num_cache_hits: float
    num_cache_misses: float
    num_expert_loads: float
    num_evictions: float
    estimated_cost: float
    tbt_violation: float


class LRUExpertCache:
    def __init__(self, cache_capacity: int):
        self.cache_capacity = cache_capacity
        self._od: "OrderedDict[ExpertKey, None]" = OrderedDict()

    def clone(self) -> "LRUExpertCache":
        other = LRUExpertCache(self.cache_capacity)
        other._od = OrderedDict(self._od)
        return other

    def access(self, expert_key: ExpertKey) -> Tuple[int, int, int, int]:
        if expert_key in self._od:
            self._od.move_to_end(expert_key)
            return 1, 0, 0, 0

        hit, miss, load, eviction = 0, 1, 1, 0
        if self.cache_capacity <= 0:
            return hit, miss, load, eviction

        if len(self._od) >= self.cache_capacity:
            self._od.popitem(last=False)
            eviction = 1
        self._od[expert_key] = None
        return hit, miss, load, eviction

    def contains(self, expert_key: ExpertKey) -> bool:
        return expert_key in self._od


class TraceData:
    def __init__(self):
        self.trace: Dict[str, Dict[int, Dict[int, Dict[int, Dict[str, Any]]]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(dict))
        )
        self.num_layers: int = 0
        self.tokens_by_run: Dict[str, List[TokenKey]] = {}


def _parse_int_list(s: str) -> List[int]:
    vals = []
    for item in s.split(","):
        item = item.strip()
        if item:
            vals.append(int(item))
    return vals


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    values_sorted = sorted(values)
    k = (len(values_sorted) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(values_sorted[int(k)])
    d0 = values_sorted[f] * (c - k)
    d1 = values_sorted[c] * (k - f)
    return float(d0 + d1)


def chunk_list(items: List[Any], chunk_size: int) -> List[List[Any]]:
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    return [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]


def read_routing_trace(trace_path: Path) -> TraceData:
    if not trace_path.exists():
        raise FileNotFoundError(f"trace file not found: {trace_path}")

    data = TraceData()
    required = [
        "run_id", "step_id", "token_position", "layer_id",
        "top_k_expert_ids", "top_k_router_scores",
    ]
    max_layer = -1

    with trace_path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at line {lineno}: {e}") from e

            missing = [k for k in required if k not in row]
            if missing:
                raise ValueError(f"Missing required fields at line {lineno}: {missing}")

            run_id = str(row["run_id"])
            step_id = int(row["step_id"])
            token_position = int(row["token_position"])
            layer_id = int(row["layer_id"])
            expert_ids = row["top_k_expert_ids"]
            scores = row["top_k_router_scores"]

            if not isinstance(expert_ids, list) or not isinstance(scores, list):
                raise ValueError(f"top_k_expert_ids/top_k_router_scores must be list at line {lineno}")
            if len(expert_ids) != len(scores):
                raise ValueError(
                    f"Length mismatch top_k_expert_ids ({len(expert_ids)}) vs top_k_router_scores ({len(scores)}) at line {lineno}"
                )

            expert_keys = [(layer_id, int(expert_id)) for expert_id in expert_ids]
            score_vals = [float(s) for s in scores]

            slot = data.trace[run_id][step_id][token_position]
            slot[layer_id] = {"experts": expert_keys, "scores": score_vals}
            if layer_id > max_layer:
                max_layer = layer_id

    data.num_layers = max_layer + 1 if max_layer >= 0 else 0

    for run_id, run_trace in data.trace.items():
        toks: List[TokenKey] = []
        for step_id, by_pos in run_trace.items():
            for token_position in by_pos.keys():
                toks.append((step_id, token_position))
        data.tokens_by_run[run_id] = sorted(set(toks), key=lambda x: (x[0], x[1]))

    return data


def _collect_unit_experts(
    run_trace: Dict[int, Dict[int, Dict[int, Dict[str, Any]]]],
    tokens: List[TokenKey],
    layers: List[int],
) -> List[ExpertKey]:
    raw: List[ExpertKey] = []
    for step_id, token_position in tokens:
        layer_map = run_trace.get(step_id, {}).get(token_position, {})
        for layer_id in layers:
            if layer_id in layer_map:
                raw.extend(layer_map[layer_id]["experts"])
    return raw


def build_atomic_units(
    run_id: str,
    run_trace: Dict[int, Dict[int, Dict[int, Dict[str, Any]]]],
    tokens_sorted: List[TokenKey],
    num_layers: int,
    token_chunk_size: int,
    layer_group_size: int,
) -> Tuple[Dict[AtomicUnitKey, Unit], int, int]:
    token_chunks = chunk_list(tokens_sorted, token_chunk_size)
    layer_groups = chunk_list(list(range(num_layers)), layer_group_size)

    units: Dict[AtomicUnitKey, Unit] = {}
    for t_idx, t_chunk in enumerate(token_chunks):
        for l_idx, l_group in enumerate(layer_groups):
            raw = _collect_unit_experts(run_trace, t_chunk, l_group)
            unique_sorted = sorted(set(raw))
            units[(t_idx, l_idx)] = Unit(
                unit_id=f"{run_id}:atomic:{t_idx}:{l_idx}",
                strategy="atomic",
                token_chunk_idx=t_idx,
                layer_group_idx=l_idx,
                tokens_in_unit=t_chunk,
                layers_in_unit=l_group,
                expert_keys_raw=raw,
                expert_keys_unique=unique_sorted,
            )
    return units, len(token_chunks), len(layer_groups)


def build_token_axis_order(num_token_chunks: int, num_layer_groups: int) -> List[AtomicUnitKey]:
    return [(t, l) for t in range(num_token_chunks) for l in range(num_layer_groups)]


def build_layer_axis_order(num_token_chunks: int, num_layer_groups: int) -> List[AtomicUnitKey]:
    return [(t, l) for l in range(num_layer_groups) for t in range(num_token_chunks)]


def build_hybrid_wavefront_order(num_token_chunks: int, num_layer_groups: int) -> List[AtomicUnitKey]:
    order: List[AtomicUnitKey] = []
    for s in range(num_token_chunks + num_layer_groups - 1):
        for t in range(num_token_chunks):
            l = s - t
            if 0 <= l < num_layer_groups:
                order.append((t, l))
    return order


def eval_unit_with_cache(unit: Unit, cache: LRUExpertCache, cost_params: CostParams) -> UnitEval:
    hits = misses = loads = evictions = 0
    for expert_key in unit.expert_keys_unique:
        h, m, ld, ev = cache.access(expert_key)
        hits += h
        misses += m
        loads += ld
        evictions += ev

    num_tokens = len(unit.tokens_in_unit)
    num_raw = len(unit.expert_keys_raw)
    num_distinct = len(unit.expert_keys_unique)
    estimated_cost = (
        num_tokens * cost_params.dense_cost_per_token
        + num_raw * cost_params.expert_compute_cost_per_access
        + hits * cost_params.cache_hit_cost
        + misses * cost_params.expert_load_cost
    )

    return UnitEval(
        num_tokens_in_unit=float(num_tokens),
        num_expert_accesses_raw=float(num_raw),
        num_distinct_experts_in_unit=float(num_distinct),
        num_cache_hits=float(hits),
        num_cache_misses=float(misses),
        num_expert_loads=float(loads),
        num_evictions=float(evictions),
        estimated_cost=float(estimated_cost),
        tbt_violation=float(1 if estimated_cost > cost_params.tbt_budget else 0),
    )


def peek_unit_cost_without_mutation(unit: Unit, cache: LRUExpertCache, cost_params: CostParams) -> float:
    # For current cost model, unit-level cost depends on cache hits/misses only.
    # Because cache access is done on unit_experts (deduped), hit/miss counts for peek
    # can be computed from membership without mutating cache.
    hits = sum(1 for e in unit.expert_keys_unique if cache.contains(e))
    misses = len(unit.expert_keys_unique) - hits
    num_tokens = len(unit.tokens_in_unit)
    num_raw = len(unit.expert_keys_raw)
    return (
        num_tokens * cost_params.dense_cost_per_token
        + num_raw * cost_params.expert_compute_cost_per_access
        + hits * cost_params.cache_hit_cost
        + misses * cost_params.expert_load_cost
    )


def aggregate_metrics(metrics_per_unit: List[UnitEval]) -> Dict[str, Any]:
    num_units = len(metrics_per_unit)
    if num_units == 0:
        return {
            "num_units": 0,
            "total_expert_accesses_raw": 0.0,
            "total_distinct_expert_accesses": 0.0,
            "total_cache_hits": 0.0,
            "total_cache_misses": 0.0,
            "cache_hit_rate": 0.0,
            "total_expert_loads": 0.0,
            "total_evictions": 0.0,
            "estimated_total_cost": 0.0,
            "estimated_avg_iteration_cost": 0.0,
            "estimated_p50_iteration_cost": 0.0,
            "estimated_p90_iteration_cost": 0.0,
            "estimated_p99_iteration_cost": 0.0,
            "tbt_budget_violations": 0.0,
            "tbt_budget_violation_rate": 0.0,
            "distinct_experts_per_iteration_mean": 0.0,
            "distinct_experts_per_iteration_p50": 0.0,
            "distinct_experts_per_iteration_p90": 0.0,
            "distinct_experts_per_iteration_p99": 0.0,
        }

    total_raw = sum(m.num_expert_accesses_raw for m in metrics_per_unit)
    total_distinct = sum(m.num_distinct_experts_in_unit for m in metrics_per_unit)
    total_hits = sum(m.num_cache_hits for m in metrics_per_unit)
    total_misses = sum(m.num_cache_misses for m in metrics_per_unit)
    total_loads = sum(m.num_expert_loads for m in metrics_per_unit)
    total_evictions = sum(m.num_evictions for m in metrics_per_unit)
    total_cost = sum(m.estimated_cost for m in metrics_per_unit)
    total_viol = sum(m.tbt_violation for m in metrics_per_unit)
    iter_costs = [m.estimated_cost for m in metrics_per_unit]
    distinct_per_iter = [m.num_distinct_experts_in_unit for m in metrics_per_unit]
    denom = total_hits + total_misses

    return {
        "num_units": int(num_units),
        "total_expert_accesses_raw": float(total_raw),
        "total_distinct_expert_accesses": float(total_distinct),
        "total_cache_hits": float(total_hits),
        "total_cache_misses": float(total_misses),
        "cache_hit_rate": float(total_hits / denom if denom > 0 else 0.0),
        "total_expert_loads": float(total_loads),
        "total_evictions": float(total_evictions),
        "estimated_total_cost": float(total_cost),
        "estimated_avg_iteration_cost": float(total_cost / num_units),
        "estimated_p50_iteration_cost": percentile(iter_costs, 0.50),
        "estimated_p90_iteration_cost": percentile(iter_costs, 0.90),
        "estimated_p99_iteration_cost": percentile(iter_costs, 0.99),
        "tbt_budget_violations": float(total_viol),
        "tbt_budget_violation_rate": float(total_viol / num_units),
        "distinct_experts_per_iteration_mean": float(mean(distinct_per_iter)),
        "distinct_experts_per_iteration_p50": percentile(distinct_per_iter, 0.50),
        "distinct_experts_per_iteration_p90": percentile(distinct_per_iter, 0.90),
        "distinct_experts_per_iteration_p99": percentile(distinct_per_iter, 0.99),
    }


def evaluate_order(
    units: Dict[AtomicUnitKey, Unit],
    order: List[AtomicUnitKey],
    cache_capacity: int,
    cost_params: CostParams,
    max_units: Optional[int],
) -> Tuple[Dict[str, Any], Set[AtomicUnitKey]]:
    cache = LRUExpertCache(cache_capacity)
    metrics: List[UnitEval] = []
    executed: Set[AtomicUnitKey] = set()
    for i, key in enumerate(order):
        if max_units is not None and i >= max_units:
            break
        m = eval_unit_with_cache(units[key], cache, cost_params)
        metrics.append(m)
        executed.add(key)
    return aggregate_metrics(metrics), executed


def frontier_candidates(remaining: Set[AtomicUnitKey], executed: Set[AtomicUnitKey]) -> List[AtomicUnitKey]:
    cands: List[AtomicUnitKey] = []
    for t, l in remaining:
        left_ok = (t == 0) or ((t - 1, l) in executed)
        up_ok = (l == 0) or ((t, l - 1) in executed)
        if left_ok or up_ok:
            cands.append((t, l))
    return cands


def tie_break(a: AtomicUnitKey, b: AtomicUnitKey) -> AtomicUnitKey:
    # smaller layer_group_idx first, then token_chunk_idx
    if (a[1], a[0]) <= (b[1], b[0]):
        return a
    return b


def init_frontier(remaining: Set[AtomicUnitKey], num_token_chunks: int, num_layer_groups: int) -> Set[AtomicUnitKey]:
    frontier: Set[AtomicUnitKey] = set()
    if (0, 0) in remaining:
        frontier.add((0, 0))
    else:
        # fallback: discover valid initial frontier
        for t, l in remaining:
            if t == 0 or l == 0:
                frontier.add((t, l))
    return frontier


def update_frontier_after_execute(
    frontier: Set[AtomicUnitKey],
    remaining: Set[AtomicUnitKey],
    executed: Set[AtomicUnitKey],
    executed_key: AtomicUnitKey,
    num_token_chunks: int,
    num_layer_groups: int,
) -> None:
    if executed_key in frontier:
        frontier.remove(executed_key)

    t, l = executed_key
    for nt, nl in ((t + 1, l), (t, l + 1)):
        if not (0 <= nt < num_token_chunks and 0 <= nl < num_layer_groups):
            continue
        cand = (nt, nl)
        if cand not in remaining:
            continue
        left_ok = (nt == 0) or ((nt - 1, nl) in executed)
        up_ok = (nl == 0) or ((nt, nl - 1) in executed)
        if left_ok or up_ok:
            frontier.add(cand)


def evaluate_adaptive_oracle_axis(
    units: Dict[AtomicUnitKey, Unit],
    num_token_chunks: int,
    num_layer_groups: int,
    cache_capacity: int,
    cost_params: CostParams,
    max_units: Optional[int],
) -> Tuple[Dict[str, Any], Set[AtomicUnitKey]]:
    remaining = set(units.keys())
    executed: Set[AtomicUnitKey] = set()
    frontier = init_frontier(remaining, num_token_chunks, num_layer_groups)
    cache = LRUExpertCache(cache_capacity)
    metrics: List[UnitEval] = []

    while remaining and (max_units is None or len(metrics) < max_units):
        cands = list(frontier) if frontier else frontier_candidates(remaining, executed) or sorted(list(remaining))
        best_key = None
        best_cost = None
        for k in cands:
            c = peek_unit_cost_without_mutation(units[k], cache, cost_params)
            if best_cost is None or c < best_cost:
                best_cost, best_key = c, k
            elif c == best_cost:
                best_key = tie_break(k, best_key)
        m = eval_unit_with_cache(units[best_key], cache, cost_params)
        metrics.append(m)
        executed.add(best_key)
        remaining.remove(best_key)
        update_frontier_after_execute(frontier, remaining, executed, best_key, num_token_chunks, num_layer_groups)

    return aggregate_metrics(metrics), executed


def evaluate_adaptive_cache_only_axis(
    units: Dict[AtomicUnitKey, Unit],
    num_token_chunks: int,
    num_layer_groups: int,
    cache_capacity: int,
    cost_params: CostParams,
    max_units: Optional[int],
    alpha: float,
    beta: float,
) -> Tuple[Dict[str, Any], Set[AtomicUnitKey]]:
    # offline cache-overlap heuristic: uses unit expert set but not full cost model.
    remaining = set(units.keys())
    executed: Set[AtomicUnitKey] = set()
    frontier = init_frontier(remaining, num_token_chunks, num_layer_groups)
    cache = LRUExpertCache(cache_capacity)
    metrics: List[UnitEval] = []

    while remaining and (max_units is None or len(metrics) < max_units):
        cands = list(frontier) if frontier else frontier_candidates(remaining, executed) or sorted(list(remaining))
        best_key = None
        best_score = None
        for k in cands:
            u = units[k]
            overlap = sum(1 for e in u.expert_keys_unique if cache.contains(e))
            n = len(u.expert_keys_unique)
            score = (-alpha * overlap) + (beta * n)
            if best_score is None or score < best_score:
                best_score, best_key = score, k
            elif score == best_score:
                best_key = tie_break(k, best_key)
        m = eval_unit_with_cache(units[best_key], cache, cost_params)
        metrics.append(m)
        executed.add(best_key)
        remaining.remove(best_key)
        update_frontier_after_execute(frontier, remaining, executed, best_key, num_token_chunks, num_layer_groups)

    return aggregate_metrics(metrics), executed


def _top_m_by_layer_from_cache(
    layer_ids: List[int],
    layer_top_cache: Dict[int, List[ExpertKey]],
    history_top_m: int,
) -> List[ExpertKey]:
    predicted: List[ExpertKey] = []
    for lid in layer_ids:
        predicted.extend(layer_top_cache.get(lid, [])[:history_top_m])
    return sorted(set(predicted))


def evaluate_adaptive_history_axis(
    units: Dict[AtomicUnitKey, Unit],
    num_token_chunks: int,
    num_layer_groups: int,
    cache_capacity: int,
    cost_params: CostParams,
    max_units: Optional[int],
    history_top_m: int,
) -> Tuple[Dict[str, Any], Set[AtomicUnitKey]]:
    # candidate selection uses history-based predicted experts, not candidate true experts.
    remaining = set(units.keys())
    executed: Set[AtomicUnitKey] = set()
    frontier = init_frontier(remaining, num_token_chunks, num_layer_groups)
    cache = LRUExpertCache(cache_capacity)
    metrics: List[UnitEval] = []
    history_counts: Dict[ExpertKey, int] = defaultdict(int)
    layer_counts: Dict[int, Dict[ExpertKey, int]] = defaultdict(dict)
    layer_top_cache: Dict[int, List[ExpertKey]] = defaultdict(list)

    while remaining and (max_units is None or len(metrics) < max_units):
        cands = list(frontier) if frontier else frontier_candidates(remaining, executed) or sorted(list(remaining))
        best_key = None
        best_score = None

        for k in cands:
            u = units[k]
            predicted = _top_m_by_layer_from_cache(u.layers_in_unit, layer_top_cache, history_top_m)
            predicted_overlap = sum(1 for e in predicted if cache.contains(e))
            predicted_missing = sum(1 for e in predicted if not cache.contains(e))
            score = (
                predicted_missing * cost_params.expert_load_cost
                - predicted_overlap * cost_params.cache_hit_cost
                + len(predicted) * cost_params.expert_compute_cost_per_access
            )
            if best_score is None or score < best_score:
                best_score, best_key = score, k
            elif score == best_score:
                best_key = tie_break(k, best_key)

        u = units[best_key]
        m = eval_unit_with_cache(u, cache, cost_params)
        metrics.append(m)

        # update history with true executed unit experts
        for e in u.expert_keys_unique:
            history_counts[e] += 1
            lid = e[0]
            layer_counts[lid][e] = history_counts[e]

        # refresh only touched layers' top-m cache
        touched_layers = set(lid for lid, _ in u.expert_keys_unique)
        for lid in touched_layers:
            items = sorted(layer_counts[lid].items(), key=lambda kv: kv[1], reverse=True)
            layer_top_cache[lid] = [k for k, _ in items[:history_top_m]]

        executed.add(best_key)
        remaining.remove(best_key)
        update_frontier_after_execute(frontier, remaining, executed, best_key, num_token_chunks, num_layer_groups)

    return aggregate_metrics(metrics), executed


def evaluate_adaptive_random_frontier_axis(
    units: Dict[AtomicUnitKey, Unit],
    num_token_chunks: int,
    num_layer_groups: int,
    cache_capacity: int,
    cost_params: CostParams,
    max_units: Optional[int],
    random_seed: int,
) -> Tuple[Dict[str, Any], Set[AtomicUnitKey]]:
    remaining = set(units.keys())
    executed: Set[AtomicUnitKey] = set()
    frontier = init_frontier(remaining, num_token_chunks, num_layer_groups)
    cache = LRUExpertCache(cache_capacity)
    metrics: List[UnitEval] = []
    rng = random.Random(random_seed)

    while remaining and (max_units is None or len(metrics) < max_units):
        cands = list(frontier) if frontier else frontier_candidates(remaining, executed) or sorted(list(remaining))
        k = rng.choice(cands)
        m = eval_unit_with_cache(units[k], cache, cost_params)
        metrics.append(m)
        executed.add(k)
        remaining.remove(k)
        update_frontier_after_execute(frontier, remaining, executed, k, num_token_chunks, num_layer_groups)

    return aggregate_metrics(metrics), executed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline simulator for MoE axis scheduling from routing trace (fair-work + ablation)")
    parser.add_argument("--trace-path", default="/root/autodl-tmp/mixtral-offloading-logs/routing_trace.jsonl")
    parser.add_argument("--output-path", default="/root/autodl-tmp/mixtral-offloading-logs/sim_results.csv")
    parser.add_argument("--cache-capacities", default="8,16,32,64")
    parser.add_argument("--token-chunk-size", type=int, default=4)
    parser.add_argument("--layer-group-size", type=int, default=4)
    parser.add_argument("--tbt-budget", type=float, default=100.0)
    parser.add_argument("--dense-cost-per-token", type=float, default=1.0)
    parser.add_argument("--expert-compute-cost-per-access", type=float, default=1.0)
    parser.add_argument("--expert-load-cost", type=float, default=10.0)
    parser.add_argument("--cache-hit-cost", type=float, default=0.1)
    parser.add_argument("--max-units", type=int, default=None)
    parser.add_argument("--history-top-m", type=int, default=2)
    parser.add_argument("--adaptive-cache-alpha", type=float, default=1.0)
    parser.add_argument("--adaptive-cache-beta", type=float, default=1.0)
    parser.add_argument("--random-seed", type=int, default=42)
    return parser.parse_args()


def select_best(rows: List[Dict[str, Any]], strategy: str) -> Optional[Dict[str, Any]]:
    cand = [r for r in rows if r["strategy"] == strategy]
    if not cand:
        return None
    cand.sort(key=lambda r: (r["estimated_total_cost"], r["estimated_p99_iteration_cost"]))
    return cand[0]


def format_row_brief(row: Optional[Dict[str, Any]]) -> str:
    if row is None:
        return "N/A"
    return (
        f"cache={row['cache_capacity']}, token_chunk={row['token_chunk_size']}, layer_group={row['layer_group_size']}, "
        f"total_cost={row['estimated_total_cost']:.3f}, p99={row['estimated_p99_iteration_cost']:.3f}, "
        f"loads={row['total_expert_loads']:.0f}, raw={row['total_expert_accesses_raw']:.0f}"
    )


def main() -> None:
    args = parse_args()

    trace_path = Path(args.trace_path)
    output_path = Path(args.output_path)
    summary_path = output_path.parent / "sim_summary.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    capacities = _parse_int_list(args.cache_capacities)
    if not capacities:
        raise ValueError("--cache-capacities is empty")

    data = read_routing_trace(trace_path)
    if data.num_layers <= 0:
        raise ValueError("No valid layers found in trace")

    cost_params = CostParams(
        dense_cost_per_token=args.dense_cost_per_token,
        expert_compute_cost_per_access=args.expert_compute_cost_per_access,
        expert_load_cost=args.expert_load_cost,
        cache_hit_cost=args.cache_hit_cost,
        tbt_budget=args.tbt_budget,
    )

    rows: List[Dict[str, Any]] = []
    warnings: List[str] = []

    strategies_order = [
        "token_axis_baseline",
        "layer_axis_baseline",
        "hybrid_axis",
        "adaptive_oracle_axis",
        "adaptive_cache_only_axis",
        "adaptive_history_axis",
        "adaptive_random_frontier_axis",
    ]

    for run_id in sorted(data.trace.keys()):
        run_trace = data.trace[run_id]
        tokens_sorted = data.tokens_by_run[run_id]

        atomic_units, num_token_chunks, num_layer_groups = build_atomic_units(
            run_id=run_id,
            run_trace=run_trace,
            tokens_sorted=tokens_sorted,
            num_layers=data.num_layers,
            token_chunk_size=args.token_chunk_size,
            layer_group_size=args.layer_group_size,
        )

        num_atomic_units = len(atomic_units)
        order_token = build_token_axis_order(num_token_chunks, num_layer_groups)
        order_layer = build_layer_axis_order(num_token_chunks, num_layer_groups)
        order_hybrid = build_hybrid_wavefront_order(num_token_chunks, num_layer_groups)

        for cache_capacity in capacities:
            per_strategy_rows: List[Dict[str, Any]] = []

            agg, exe = evaluate_order(atomic_units, order_token, cache_capacity, cost_params, args.max_units)
            row = {
                "run_id": run_id,
                "strategy": "token_axis_baseline",
                "cache_capacity": cache_capacity,
                "token_chunk_size": args.token_chunk_size,
                "layer_group_size": args.layer_group_size,
                "tbt_budget": args.tbt_budget,
                "num_atomic_units": num_atomic_units,
                "num_executed_units": len(exe),
                "work_conservation_ok": len(exe) == num_atomic_units,
            }
            row.update(agg)
            rows.append(row)
            per_strategy_rows.append(row)

            agg, exe = evaluate_order(atomic_units, order_layer, cache_capacity, cost_params, args.max_units)
            row = {
                "run_id": run_id,
                "strategy": "layer_axis_baseline",
                "cache_capacity": cache_capacity,
                "token_chunk_size": args.token_chunk_size,
                "layer_group_size": args.layer_group_size,
                "tbt_budget": args.tbt_budget,
                "num_atomic_units": num_atomic_units,
                "num_executed_units": len(exe),
                "work_conservation_ok": len(exe) == num_atomic_units,
            }
            row.update(agg)
            rows.append(row)
            per_strategy_rows.append(row)

            agg, exe = evaluate_order(atomic_units, order_hybrid, cache_capacity, cost_params, args.max_units)
            row = {
                "run_id": run_id,
                "strategy": "hybrid_axis",
                "cache_capacity": cache_capacity,
                "token_chunk_size": args.token_chunk_size,
                "layer_group_size": args.layer_group_size,
                "tbt_budget": args.tbt_budget,
                "num_atomic_units": num_atomic_units,
                "num_executed_units": len(exe),
                "work_conservation_ok": len(exe) == num_atomic_units,
            }
            row.update(agg)
            rows.append(row)
            per_strategy_rows.append(row)

            agg, exe = evaluate_adaptive_oracle_axis(
                atomic_units, num_token_chunks, num_layer_groups, cache_capacity, cost_params, args.max_units
            )
            row = {
                "run_id": run_id,
                "strategy": "adaptive_oracle_axis",
                "cache_capacity": cache_capacity,
                "token_chunk_size": args.token_chunk_size,
                "layer_group_size": args.layer_group_size,
                "tbt_budget": args.tbt_budget,
                "num_atomic_units": num_atomic_units,
                "num_executed_units": len(exe),
                "work_conservation_ok": len(exe) == num_atomic_units,
            }
            row.update(agg)
            rows.append(row)
            per_strategy_rows.append(row)

            # compatibility alias for downstream tools that still look for adaptive_axis
            row_alias = dict(row)
            row_alias["strategy"] = "adaptive_axis"
            rows.append(row_alias)

            agg, exe = evaluate_adaptive_cache_only_axis(
                atomic_units,
                num_token_chunks,
                num_layer_groups,
                cache_capacity,
                cost_params,
                args.max_units,
                alpha=args.adaptive_cache_alpha,
                beta=args.adaptive_cache_beta,
            )
            row = {
                "run_id": run_id,
                "strategy": "adaptive_cache_only_axis",
                "cache_capacity": cache_capacity,
                "token_chunk_size": args.token_chunk_size,
                "layer_group_size": args.layer_group_size,
                "tbt_budget": args.tbt_budget,
                "num_atomic_units": num_atomic_units,
                "num_executed_units": len(exe),
                "work_conservation_ok": len(exe) == num_atomic_units,
            }
            row.update(agg)
            rows.append(row)
            per_strategy_rows.append(row)

            agg, exe = evaluate_adaptive_history_axis(
                atomic_units,
                num_token_chunks,
                num_layer_groups,
                cache_capacity,
                cost_params,
                args.max_units,
                history_top_m=args.history_top_m,
            )
            row = {
                "run_id": run_id,
                "strategy": "adaptive_history_axis",
                "cache_capacity": cache_capacity,
                "token_chunk_size": args.token_chunk_size,
                "layer_group_size": args.layer_group_size,
                "tbt_budget": args.tbt_budget,
                "num_atomic_units": num_atomic_units,
                "num_executed_units": len(exe),
                "work_conservation_ok": len(exe) == num_atomic_units,
            }
            row.update(agg)
            rows.append(row)
            per_strategy_rows.append(row)

            agg, exe = evaluate_adaptive_random_frontier_axis(
                atomic_units,
                num_token_chunks,
                num_layer_groups,
                cache_capacity,
                cost_params,
                args.max_units,
                random_seed=args.random_seed,
            )
            row = {
                "run_id": run_id,
                "strategy": "adaptive_random_frontier_axis",
                "cache_capacity": cache_capacity,
                "token_chunk_size": args.token_chunk_size,
                "layer_group_size": args.layer_group_size,
                "tbt_budget": args.tbt_budget,
                "num_atomic_units": num_atomic_units,
                "num_executed_units": len(exe),
                "work_conservation_ok": len(exe) == num_atomic_units,
            }
            row.update(agg)
            rows.append(row)
            per_strategy_rows.append(row)

            raw_vals = [r["total_expert_accesses_raw"] for r in per_strategy_rows]
            distinct_vals = [r["total_distinct_expert_accesses"] for r in per_strategy_rows]
            exec_vals = [r["num_executed_units"] for r in per_strategy_rows]

            if len(set(raw_vals)) != 1:
                warnings.append(f"WARNING run={run_id} cache={cache_capacity}: total_expert_accesses_raw mismatch {raw_vals}")
            if len(set(distinct_vals)) != 1:
                warnings.append(f"WARNING run={run_id} cache={cache_capacity}: total_distinct_expert_accesses mismatch {distinct_vals}")
            if len(set(exec_vals)) != 1:
                warnings.append(f"WARNING run={run_id} cache={cache_capacity}: num_executed_units mismatch {exec_vals}")

    fieldnames = [
        "run_id",
        "strategy",
        "cache_capacity",
        "token_chunk_size",
        "layer_group_size",
        "num_atomic_units",
        "num_executed_units",
        "work_conservation_ok",
        "num_units",
        "total_expert_accesses_raw",
        "total_distinct_expert_accesses",
        "total_cache_hits",
        "total_cache_misses",
        "cache_hit_rate",
        "total_expert_loads",
        "total_evictions",
        "estimated_total_cost",
        "estimated_avg_iteration_cost",
        "estimated_p50_iteration_cost",
        "estimated_p90_iteration_cost",
        "estimated_p99_iteration_cost",
        "tbt_budget",
        "tbt_budget_violations",
        "tbt_budget_violation_rate",
        "distinct_experts_per_iteration_mean",
        "distinct_experts_per_iteration_p50",
        "distinct_experts_per_iteration_p90",
        "distinct_experts_per_iteration_p99",
    ]

    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    total_run_ids = len(data.trace)
    total_token_keys = sum(len(v) for v in data.tokens_by_run.values())

    summary_lines = [
        "Offline MoE Axis Scheduling Simulation Summary (fair-work + ablation)",
        "",
        f"trace_path: {trace_path}",
        f"output_path: {output_path}",
        f"run_ids: {total_run_ids}",
        f"token_keys(total across runs): {total_token_keys}",
        f"num_layers(inferred): {data.num_layers}",
        "",
        "Best result by strategy (min estimated_total_cost):",
    ]

    for s in strategies_order:
        b = select_best(rows, s)
        summary_lines.append(f"- {s}: {format_row_brief(b)}")

    summary_lines.append("")
    summary_lines.append("Consistency checks:")
    if warnings:
        summary_lines.append("- WARNING: mismatches found")
        summary_lines.extend([f"  {w}" for w in warnings])
    else:
        summary_lines.append("- OK: total_expert_accesses_raw / total_distinct_expert_accesses / num_executed_units all match across strategies per setting")

    summary_lines.extend([
        "",
        "Note:",
        "- adaptive_oracle_axis is an offline upper bound using candidate true expert sets.",
        "- adaptive_cache_only_axis uses cache-overlap heuristic score = -alpha*overlap + beta*num_distinct.",
        "- adaptive_history_axis selects by history-based predicted experts (not candidate true experts).",
        "- adaptive_random_frontier_axis is a frontier-only random control.",
        "- v2 still does not separate prefill/decode; it simulates access order over token_key=(step_id, token_position).",
    ])

    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print(f"[Done] Wrote CSV: {output_path}")
    print(f"[Done] Wrote summary: {summary_path}")
    print(f"[Done] Rows: {len(rows)}")
    if warnings:
        print(f"[Warn] Consistency warnings: {len(warnings)}")


if __name__ == "__main__":
    main()
