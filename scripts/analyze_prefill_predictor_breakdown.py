#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze prefill predictor per-layer and coverage breakdowns")
    p.add_argument(
        "--details-jsonl",
        default="/root/autodl-tmp/eval_confidence_top2/prefill_predictor_details.jsonl",
    )
    p.add_argument(
        "--output-dir",
        default="/root/autodl-tmp/prefill_predictor_breakdown",
    )
    return p.parse_args()


def _safe_div(a: float, b: int) -> float:
    if b <= 0:
        return 0.0
    return float(a) / float(b)


def _row_metrics(rows: List[Dict]) -> Dict:
    n = len(rows)
    if n == 0:
        return {
            "num_tokens": 0,
            "top1_exact_acc": 0.0,
            "top2_set_acc": 0.0,
            "top2_hit_rate": 0.0,
            "any_hit_rate": 0.0,
            "avg_confidence_sum_top2": 0.0,
            "avg_confidence_margin_2_3": 0.0,
        }

    top1_exact = 0.0
    top2_set = 0.0
    top2_hit = 0.0
    any_hit = 0.0
    cs_sum = 0.0
    cm_sum = 0.0
    for r in rows:
        pred = r["pred_top2"]
        real = r["real_top2"]
        hit_top1 = pred[0] == real[0]
        same_set = set(pred) == set(real)
        hit1 = 1 if real[0] in pred else 0
        hit2 = 1 if real[1] in pred else 0

        top1_exact += 1.0 if hit_top1 else 0.0
        top2_set += 1.0 if same_set else 0.0
        top2_hit += 0.5 * (hit1 + hit2)
        any_hit += 1.0 if (hit1 + hit2) > 0 else 0.0
        cs_sum += float(r["confidence_sum_top2"])
        cm_sum += float(r["confidence_margin_2_3"])

    return {
        "num_tokens": n,
        "top1_exact_acc": _safe_div(top1_exact, n),
        "top2_set_acc": _safe_div(top2_set, n),
        "top2_hit_rate": _safe_div(top2_hit, n),
        "any_hit_rate": _safe_div(any_hit, n),
        "avg_confidence_sum_top2": _safe_div(cs_sum, n),
        "avg_confidence_margin_2_3": _safe_div(cm_sum, n),
    }


def _coverage_metrics(rows: List[Dict]) -> Dict:
    n = len(rows)
    if n == 0:
        return {
            "num_tokens": 0,
            "real_top1_covered_by_pred_top2_rate": 0.0,
            "real_top2_covered_by_pred_top2_rate": 0.0,
            "both_real_top1_top2_covered_rate": 0.0,
            "only_real_top1_covered_rate": 0.0,
            "only_real_top2_covered_rate": 0.0,
            "neither_covered_rate": 0.0,
        }

    c_top1 = 0
    c_top2 = 0
    c_both = 0
    c_only1 = 0
    c_only2 = 0
    c_neither = 0
    for r in rows:
        pred = r["pred_top2"]
        real = r["real_top2"]
        h1 = real[0] in pred
        h2 = real[1] in pred
        c_top1 += int(h1)
        c_top2 += int(h2)
        c_both += int(h1 and h2)
        c_only1 += int(h1 and (not h2))
        c_only2 += int((not h1) and h2)
        c_neither += int((not h1) and (not h2))

    return {
        "num_tokens": n,
        "real_top1_covered_by_pred_top2_rate": _safe_div(c_top1, n),
        "real_top2_covered_by_pred_top2_rate": _safe_div(c_top2, n),
        "both_real_top1_top2_covered_rate": _safe_div(c_both, n),
        "only_real_top1_covered_rate": _safe_div(c_only1, n),
        "only_real_top2_covered_rate": _safe_div(c_only2, n),
        "neither_covered_rate": _safe_div(c_neither, n),
    }


def _group_rows(rows: Iterable[Dict], key: str) -> Dict[int, List[Dict]]:
    out: Dict[int, List[Dict]] = defaultdict(list)
    for r in rows:
        out[int(r[key])].append(r)
    return out


def _to_rank_list(group_metrics: Dict[int, Dict], topn: int = 5) -> Dict[str, List[Dict]]:
    arr = [{"layer": k, **v} for k, v in group_metrics.items()]
    arr_sorted = sorted(arr, key=lambda x: (x["top2_hit_rate"], x["layer"]))
    bottom = arr_sorted[:topn]
    top = list(reversed(arr_sorted[-topn:]))
    return {"bottom": bottom, "top": top}


def _write_csv(path: Path, rows: List[Dict], fieldnames: List[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    details_path = Path(args.details_jsonl)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict] = []
    with details_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    by_distance: Dict[int, List[Dict]] = {1: [], 2: []}
    for r in rows:
        d = int(r["distance"])
        if d in by_distance:
            by_distance[d].append(r)

    source_layer_metrics = {}
    target_layer_metrics = {}
    source_csv_rows: List[Dict] = []
    target_csv_rows: List[Dict] = []
    layer_rank_summary = {"distance_1": {}, "distance_2": {}}

    metric_fields = [
        "num_tokens",
        "top1_exact_acc",
        "top2_set_acc",
        "top2_hit_rate",
        "any_hit_rate",
        "avg_confidence_sum_top2",
        "avg_confidence_margin_2_3",
    ]

    for d in [1, 2]:
        key = f"distance_{d}"
        source_groups = _group_rows(by_distance[d], "source_layer")
        target_groups = _group_rows(by_distance[d], "target_layer")

        s_metrics = {layer: _row_metrics(gr) for layer, gr in sorted(source_groups.items())}
        t_metrics = {layer: _row_metrics(gr) for layer, gr in sorted(target_groups.items())}
        source_layer_metrics[key] = s_metrics
        target_layer_metrics[key] = t_metrics

        s_rank = _to_rank_list(s_metrics, topn=5)
        t_rank = _to_rank_list(t_metrics, topn=5)
        layer_rank_summary[key] = {
            "source_layer_bottom5_by_top2_hit_rate": s_rank["bottom"],
            "source_layer_top5_by_top2_hit_rate": s_rank["top"],
            "target_layer_bottom5_by_top2_hit_rate": t_rank["bottom"],
            "target_layer_top5_by_top2_hit_rate": t_rank["top"],
        }

        for layer, m in s_metrics.items():
            source_csv_rows.append({"distance": d, "source_layer": layer, **m})
        for layer, m in t_metrics.items():
            target_csv_rows.append({"distance": d, "target_layer": layer, **m})

    (out_dir / "source_layer_metrics.json").write_text(
        json.dumps(source_layer_metrics, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "target_layer_metrics.json").write_text(
        json.dumps(target_layer_metrics, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "layer_rank_summary.json").write_text(
        json.dumps(layer_rank_summary, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_csv(
        out_dir / "source_layer_metrics.csv",
        source_csv_rows,
        ["distance", "source_layer"] + metric_fields,
    )
    _write_csv(
        out_dir / "target_layer_metrics.csv",
        target_csv_rows,
        ["distance", "target_layer"] + metric_fields,
    )

    rank_md = []
    for d in [1, 2]:
        key = f"distance_{d}"
        rank_md.append(f"## distance={d}")
        rank_md.append("### bottom 5 source_layer by top2_hit_rate")
        for x in layer_rank_summary[key]["source_layer_bottom5_by_top2_hit_rate"]:
            rank_md.append(f"- layer={x['layer']}, top2_hit_rate={x['top2_hit_rate']:.6f}, num_tokens={x['num_tokens']}")
        rank_md.append("### top 5 source_layer by top2_hit_rate")
        for x in layer_rank_summary[key]["source_layer_top5_by_top2_hit_rate"]:
            rank_md.append(f"- layer={x['layer']}, top2_hit_rate={x['top2_hit_rate']:.6f}, num_tokens={x['num_tokens']}")
        rank_md.append("### bottom 5 target_layer by top2_hit_rate")
        for x in layer_rank_summary[key]["target_layer_bottom5_by_top2_hit_rate"]:
            rank_md.append(f"- layer={x['layer']}, top2_hit_rate={x['top2_hit_rate']:.6f}, num_tokens={x['num_tokens']}")
        rank_md.append("### top 5 target_layer by top2_hit_rate")
        for x in layer_rank_summary[key]["target_layer_top5_by_top2_hit_rate"]:
            rank_md.append(f"- layer={x['layer']}, top2_hit_rate={x['top2_hit_rate']:.6f}, num_tokens={x['num_tokens']}")
        rank_md.append("")
    (out_dir / "layer_rank_summary.md").write_text("\n".join(rank_md).strip() + "\n", encoding="utf-8")

    # Coverage summary overall + by source layer + confidence thresholds.
    cov_overall = {}
    cov_by_source_rows: List[Dict] = []
    cov_confidence = {}
    thresholds = [0.0, 0.5, 0.7]

    for d in [1, 2]:
        key = f"distance_{d}"
        drows = by_distance[d]
        cov_overall[key] = _coverage_metrics(drows)

        source_groups = _group_rows(drows, "source_layer")
        for source_layer, srows in sorted(source_groups.items()):
            cov_by_source_rows.append(
                {"distance": d, "source_layer": source_layer, **_coverage_metrics(srows)}
            )

        conf_stats = {}
        total = len(drows)
        for t in thresholds:
            selected = [r for r in drows if float(r["confidence_sum_top2"]) >= t]
            c = _coverage_metrics(selected)
            conf_stats[str(t)] = {
                "coverage_ratio": _safe_div(len(selected), total),
                "selected_real_top1_covered_by_pred_top2_rate": c["real_top1_covered_by_pred_top2_rate"],
                "selected_real_top2_covered_by_pred_top2_rate": c["real_top2_covered_by_pred_top2_rate"],
                "selected_both_covered_rate": c["both_real_top1_top2_covered_rate"],
                "selected_only_real_top1_covered_rate": c["only_real_top1_covered_rate"],
                "selected_only_real_top2_covered_rate": c["only_real_top2_covered_rate"],
                "selected_neither_covered_rate": c["neither_covered_rate"],
                "selected_num_tokens": c["num_tokens"],
            }
        cov_confidence[key] = conf_stats

    (out_dir / "top1_top2_coverage_summary.json").write_text(
        json.dumps(cov_overall, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "top1_top2_coverage_by_confidence.json").write_text(
        json.dumps(cov_confidence, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_csv(
        out_dir / "top1_top2_coverage_by_source_layer.csv",
        cov_by_source_rows,
        [
            "distance",
            "source_layer",
            "num_tokens",
            "real_top1_covered_by_pred_top2_rate",
            "real_top2_covered_by_pred_top2_rate",
            "both_real_top1_top2_covered_rate",
            "only_real_top1_covered_rate",
            "only_real_top2_covered_rate",
            "neither_covered_rate",
        ],
    )

    cov_md = []
    for d in [1, 2]:
        k = f"distance_{d}"
        x = cov_overall[k]
        cov_md.append(f"## distance={d}")
        cov_md.append(f"- real_top1_covered_by_pred_top2_rate: {x['real_top1_covered_by_pred_top2_rate']:.6f}")
        cov_md.append(f"- real_top2_covered_by_pred_top2_rate: {x['real_top2_covered_by_pred_top2_rate']:.6f}")
        cov_md.append(f"- both_real_top1_top2_covered_rate: {x['both_real_top1_top2_covered_rate']:.6f}")
        cov_md.append(f"- only_real_top1_covered_rate: {x['only_real_top1_covered_rate']:.6f}")
        cov_md.append(f"- only_real_top2_covered_rate: {x['only_real_top2_covered_rate']:.6f}")
        cov_md.append(f"- neither_covered_rate: {x['neither_covered_rate']:.6f}")
        cov_md.append("")
    (out_dir / "top1_top2_coverage_summary.md").write_text("\n".join(cov_md).strip() + "\n", encoding="utf-8")

    conf_md = []
    for d in [1, 2]:
        conf_md.append(f"## distance={d}")
        for t in thresholds:
            x = cov_confidence[f"distance_{d}"][str(t)]
            conf_md.append(f"### threshold={t}")
            conf_md.append(f"- coverage_ratio: {x['coverage_ratio']:.6f}")
            conf_md.append(f"- selected_real_top1_covered_by_pred_top2_rate: {x['selected_real_top1_covered_by_pred_top2_rate']:.6f}")
            conf_md.append(f"- selected_real_top2_covered_by_pred_top2_rate: {x['selected_real_top2_covered_by_pred_top2_rate']:.6f}")
            conf_md.append(f"- selected_both_covered_rate: {x['selected_both_covered_rate']:.6f}")
            conf_md.append(f"- selected_only_real_top1_covered_rate: {x['selected_only_real_top1_covered_rate']:.6f}")
            conf_md.append(f"- selected_only_real_top2_covered_rate: {x['selected_only_real_top2_covered_rate']:.6f}")
            conf_md.append(f"- selected_neither_covered_rate: {x['selected_neither_covered_rate']:.6f}")
            conf_md.append(f"- selected_num_tokens: {x['selected_num_tokens']}")
        conf_md.append("")
    (out_dir / "top1_top2_coverage_by_confidence.md").write_text(
        "\n".join(conf_md).strip() + "\n",
        encoding="utf-8",
    )

    print(f"[Info] Loaded rows: {len(rows)}")
    print(f"[Info] Wrote outputs to: {out_dir}")


if __name__ == "__main__":
    main()
