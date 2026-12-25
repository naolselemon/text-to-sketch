
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median
from typing import Callable

import numpy as np

sys.setrecursionlimit(1000000)

from pipeline.ordering import (
    order_continuity_greedy,
    order_continuity_topology,
    order_outer_to_inner,
    order_directional_bias,
    order_greedy_nearest_neighbor,
    order_tsp,
)
from pipeline.stroke5 import strokes_to_stroke5
from pipeline.vectorization import (
    THRESHOLD_PROFILES,
    CenterlineBranch,
    read_grayscale_image,
    vectorize_image,
    vectorize_image_with_stats,
)
from utils.tokenizer import ErrorFeedbackQuantizer

Point = tuple[int, int]
Stroke = list[Point]
Orderer = Callable[[list[Stroke]], list[Stroke]]

METHODS = ("continuity_greedy", "continuity_topology", "outer_to_inner", "directional_bias", "nn_greedy", "tsp")
METHOD_LABELS = {
    "continuity_greedy": "Continuity-greedy",
    "continuity_topology": "Continuity-topology",
    "outer_to_inner": "Outer-to-inner",
    "directional_bias": "Directional bias",
    "nn_greedy": "NN-greedy",
    "tsp": "TSP",
}
ORDERERS: dict[str, Orderer] = {
    "directional_bias": order_directional_bias,
    "nn_greedy": order_greedy_nearest_neighbor,
    "tsp": order_tsp,
}

METRICS = {
    "output_stroke_count": {
        "label": "Output strokes",
        "direction": "lower",
    },
    "branch_join_count": {
        "label": "Branch joins",
        "direction": "higher",
    },
    "branch_join_rate": {
        "label": "Branch join rate",
        "direction": "higher",
    },
    "pen_lift_count": {
        "label": "Pen lifts",
        "direction": "lower",
    },
    "joinable_pen_lift_count": {
        "label": "Joinable pen lifts",
        "direction": "lower",
    },
    "mean_continuous_trajectory_length_px": {
        "label": "Mean continuous trajectory length (px)",
        "direction": "higher",
    },
    "median_continuous_trajectory_length_px": {
        "label": "Median continuous trajectory length (px)",
        "direction": "higher",
    },
    "max_continuous_trajectory_length_px": {
        "label": "Maximum continuous trajectory length (px)",
        "direction": "higher",
    },
    "output_point_count": {
        "label": "Output points",
        "direction": "lower",
    },
    "token_length": {
        "label": "Encoded tokens",
        "direction": "lower",
    },
    "separator_token_count": {
        "label": "Separator tokens",
        "direction": "lower",
    },
    "modeled_drawing_duration_seconds": {
        "label": "Modeled drawing duration (s)",
        "direction": "lower",
    },
    "adjacency_status": {
        "label": "Adjacency status",
        "direction": "higher",
        "categorical": True,
    },
    "adjacency_join_count": {
        "label": "Adjacency join count",
        "direction": "higher",
    },
    "adjacency_precision": {
        "label": "Adjacency precision",
        "direction": "higher",
    },
    "adjacency_recall": {
        "label": "Adjacency recall",
        "direction": "higher",
    },
    "adjacency_f1": {
        "label": "Adjacency F1",
        "direction": "higher",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare ordering methods quantitatively under fixed controls using "
            "identical vectorized input."
        )
    )
    parser.add_argument(
        "--sketches-dir",
        type=Path,
        required=True,
        help="Directory containing source PNG sketches; searched recursively.",
    )
    parser.add_argument(
        "--codebook",
        type=Path,
        required=True,
        help="Path to the shared two-dimensional codebook.npy.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination for the complete JSON evidence report.",
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=None,
        help=(
            "Destination for the presentation-ready Markdown summary. "
            "Default: the JSON output path with a .md suffix."
        ),
    )
    parser.add_argument(
        "--methods",
        type=str,
        nargs="+",
        choices=list(METHODS),
        default=list(METHODS),
        help=(
            "Ordering methods to evaluate. Default evaluates all methods. "
            f"Available: {', '.join(METHODS)}."
        ),
    )
    parser.add_argument(
        "--reference-method",
        type=str,
        choices=list(METHODS),
        default="continuity_topology",
        help=(
            "Reference method for head-to-head comparisons. Defaults to "
            "continuity_topology; falls back to the first selected method if not "
            "in --methods."
        ),
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Optional deterministic sample size; default evaluates every PNG.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Sampling seed used only when --samples is supplied.",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.5,
        help="Fixed RDP epsilon in source-image pixels.",
    )
    parser.add_argument(
        "--threshold-profile",
        choices=THRESHOLD_PROFILES,
        default="hysteresis",
        help="Fixed centerline threshold profile.",
    )
    parser.add_argument(
        "--junction-tolerance",
        type=float,
        default=2.0,
        help="Continuity and joinable-lift endpoint tolerance in pixels.",
    )
    parser.add_argument(
        "--normalization-extent",
        type=float,
        default=1.0,
        help="Fixed Stroke-5 normalization extent used for every method.",
    )
    parser.add_argument(
        "--min-stroke-duration",
        type=float,
        default=0.10,
        help="Minimum modeled duration of one trajectory in seconds.",
    )
    parser.add_argument(
        "--delay-between-strokes",
        type=float,
        default=0.15,
        help="Modeled delay for each pen lift in seconds.",
    )
    args = parser.parse_args()

    if args.samples is not None and args.samples <= 0:
        parser.error("--samples must be positive")
    if args.epsilon < 0:
        parser.error("--epsilon must be non-negative")
    if args.junction_tolerance < 0:
        parser.error("--junction-tolerance must be non-negative")
    if args.normalization_extent <= 0:
        parser.error("--normalization-extent must be positive")
    if args.min_stroke_duration < 0:
        parser.error("--min-stroke-duration must be non-negative")
    if args.delay_between_strokes < 0:
        parser.error("--delay-between-strokes must be non-negative")
    if args.reference_method not in args.methods:
        parser.error(
            f"--reference-method {args.reference_method!r} must be one of "
            f"--methods: {', '.join(args.methods)}"
        )
    return args


def euclidean_distance(first: Point, second: Point) -> float:
    return math.hypot(first[0] - second[0], first[1] - second[1])


def trajectory_length(stroke: Stroke) -> float:
    return math.fsum(
        euclidean_distance(first, second)
        for first, second in zip(stroke, stroke[1:])
    )


def select_images(
    sketches_dir: Path,
    *,
    samples: int | None,
    seed: int,
) -> list[Path]:
    if not sketches_dir.is_dir():
        raise NotADirectoryError(f"Sketch directory not found: {sketches_dir}")

    paths = sorted(
        path
        for path in sketches_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".png"
    )
    if not paths:
        raise FileNotFoundError(f"No PNG sketches found under {sketches_dir}")
    if samples is None:
        return paths
    if samples > len(paths):
        raise ValueError(
            f"Requested {samples} samples, but only {len(paths)} PNG files exist"
        )
    return sorted(random.Random(seed).sample(paths, samples))


def _to_centerline_branches(
    strokes: list[Stroke],
) -> list[CenterlineBranch]:

    return [
        CenterlineBranch(
            branch_id=i,
            points=list(s),
            start_node_id=i * 2,
            end_node_id=i * 2 + 1,
            component_id=i,
            is_loop=(len(s) > 2 and s[0] == s[-1]),
        )
        for i, s in enumerate(strokes)
    ]


def _close_points(a: tuple, b: tuple, tolerance: float) -> bool:
    return abs(a[0] - b[0]) <= tolerance and abs(a[1] - b[1]) <= tolerance


def _decompose_output_to_branches_rich(
    ordered: list[Stroke],
    branches: list[CenterlineBranch],
    tolerance: float = 0.0,
) -> list[tuple[tuple[int, int, int], ...]] | None:
    branch_points = [list(b.points) for b in branches]
    start_map: dict[tuple, list[int]] = {}
    end_map: dict[tuple, list[int]] = {}
    branch_nodes: dict[int, tuple[int, int]] = {}
    for idx, (b, points) in enumerate(zip(branches, branch_points)):
        start_map.setdefault(tuple(points[0]), []).append(idx)
        end_map.setdefault(tuple(points[-1]), []).append(idx)
        branch_nodes[idx] = (b.start_node_id, b.end_node_id)

    stroke_order = sorted(range(len(ordered)), key=lambda i: len(ordered[i]), reverse=True)
    used: set[int] = set()
    per_stroke: list[tuple[tuple[int, int, int], ...] | None] = [None] * len(ordered)

    def candidates_at(
        stroke: list[tuple], position: int, prev_exit_node: int | None
    ) -> list[tuple[int, int, int, int]]:
        stroke_length = len(stroke)
        options: dict[int, tuple[int, int, int, bool]] = {}

        def consider(
            idx: int,
            oriented: list[tuple],
            consume: int,
            entry_node: int,
            exit_node: int,
            node_sharing: bool,
        ) -> None:
            if consume <= 0 or idx in used:
                return
            if position + consume > stroke_length:
                return
            if all(_close_points(oriented[k], stroke[position + k], tolerance) for k in range(consume)):
                existing = options.get(idx)
                if existing is None or consume > existing[0] or (
                    consume == existing[0] and node_sharing and not existing[3]
                ):
                    options[idx] = (consume, entry_node, exit_node, node_sharing)

        if position == 0:
            point = stroke[0]
            for idx in list(start_map.get(point, [])) + list(end_map.get(point, [])):
                if idx in used:
                    continue
                points = branch_points[idx]
                if not points:
                    continue
                start_node, end_node = branch_nodes[idx]
                consider(idx, points, len(points), start_node, end_node, False)
                consider(idx, points[::-1], len(points), end_node, start_node, False)
        else:
            if prev_exit_node is None:
                return []
            prev_point = stroke[position - 1]
            for idx in list(start_map.get(prev_point, [])) + list(end_map.get(prev_point, [])):
                if idx in used:
                    continue
                points = branch_points[idx]
                length = len(points)
                if length < 2:
                    continue
                start_node, end_node = branch_nodes[idx]
                if _close_points(points[0], prev_point, tolerance):
                    consider(idx, points[1:], length - 1, start_node, end_node, start_node == prev_exit_node)
                if _close_points(points[-1], prev_point, tolerance):
                    consider(idx, points[-2::-1], length - 1, end_node, start_node, end_node == prev_exit_node)

        result = [(consume, idx, entry, exit_) for idx, (consume, entry, exit_, _) in options.items()]
        result.sort(key=lambda x: (-x[0], x[1]))
        return [(consume, idx, entry, exit_) for consume, idx, entry, exit_ in result]

    for stroke_index in stroke_order:
        stroke = ordered[stroke_index]
        stroke_length = len(stroke)
        sequence: list[tuple[int, int, int]] = []
        prev_exit_node: int | None = None
        pos = 0
        while pos < stroke_length:
            best = candidates_at(stroke, pos, prev_exit_node)
            if not best:
                return None
            consume, idx, entry, exit_node = best[0]
            sequence.append((idx, entry, exit_node))
            used.add(idx)
            prev_exit_node = exit_node
            pos += consume
        per_stroke[stroke_index] = tuple(sequence)

    return [sequence for sequence in per_stroke if sequence is not None]


def _decompose_output_to_branches(
    ordered: list[Stroke],
    branches: list[CenterlineBranch],
    tolerance: float = 0.0,
) -> list[tuple[int, ...]] | None:
    rich = _decompose_output_to_branches_rich(ordered, branches, tolerance)
    if rich is None:
        return None
    sequences: list[tuple[int, ...]] = []
    for stroke in rich:
        indices = tuple(idx for idx, _entry, _exit in stroke)
        for (a_idx, _a_entry, a_exit), (c_idx, c_entry, _c_exit) in zip(stroke, stroke[1:]):
            if a_exit != c_entry:
                return None
        sequences.append(indices)
    return sequences


def _compute_adjacency_metrics(
    ordered: list[Stroke],
    branches: list[CenterlineBranch],
    tolerance: float = 0.0,
) -> dict[str, object]:
    null_metrics = {
        "adjacency_status": "uncomputable",
        "adjacency_join_count": None,
        "adjacency_precision": None,
        "adjacency_recall": None,
        "adjacency_f1": None,
    }
    if not branches or not ordered:
        return null_metrics

    decomposition = _decompose_output_to_branches_rich(ordered, branches, tolerance)
    if decomposition is None:
        return null_metrics

    node_to_branches: dict[int, set[int]] = defaultdict(set)
    for idx, branch in enumerate(branches):
        node_to_branches[branch.start_node_id].add(idx)
        node_to_branches[branch.end_node_id].add(idx)
    true_pairs: set[tuple[int, int]] = set()
    for idxs in node_to_branches.values():
        if len(idxs) > 1:
            ordered_idxs = sorted(idxs)
            for i in range(len(ordered_idxs)):
                for j in range(i + 1, len(ordered_idxs)):
                    true_pairs.add((ordered_idxs[i], ordered_idxs[j]))

    joined_pairs: set[tuple[int, int]] = set()
    for sequence in decomposition:
        for (_a, _a_entry, a_exit), (c, c_entry, _c_exit) in zip(sequence, sequence[1:]):
            if a_exit == c_entry:
                joined_pairs.add((min(_a, c), max(_a, c)))

    join_count = len(joined_pairs)

    if not joined_pairs:
        recall = 0.0 if true_pairs else None
        return {
            "adjacency_status": "no_joins",
            "adjacency_join_count": 0,
            "adjacency_precision": None,
            "adjacency_recall": recall,
            "adjacency_f1": None,
        }

    true_joins = joined_pairs & true_pairs
    false_joins = joined_pairs - true_pairs
    precision = len(true_joins) / len(joined_pairs)
    recall = len(true_joins) / len(true_pairs) if true_pairs else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "adjacency_status": "ok",
        "adjacency_join_count": join_count,
        "adjacency_precision": float(precision),
        "adjacency_recall": float(recall),
        "adjacency_f1": float(f1),
    }


def apply_orderer(
    method: str,
    source_strokes: list[Stroke],
    *,
    junction_tolerance: float,
    branches: list[CenterlineBranch] | None = None,
) -> list[Stroke]:
    strokes = copy.deepcopy(source_strokes)
    branch_copy = copy.deepcopy(branches) if branches is not None else None

    if method == "continuity_topology":
        branch_input = (
            branch_copy if branch_copy is not None else _to_centerline_branches(strokes)
        )
        return order_continuity_topology(branch_input)
    if method == "outer_to_inner":
        if branch_copy is not None:
            return order_outer_to_inner(branch_copy)
        return order_outer_to_inner(_to_centerline_branches(strokes))
    if method == "continuity_greedy":
        return order_continuity_greedy(
            strokes,
            junction_tolerance=junction_tolerance,
        )
    return ORDERERS[method](strokes)


def modeled_drawing_duration(
    trajectory_lengths: list[float],
    *,
    min_stroke_duration: float,
    delay_between_strokes: float,
) -> float:
    stroke_time = math.fsum(
        max(min_stroke_duration, 0.04 * math.sqrt(length))
        for length in trajectory_lengths
    )
    lift_time = max(0, len(trajectory_lengths) - 1) * delay_between_strokes
    return stroke_time + lift_time


def evaluate_method(
    *,
    source_image: Path,
    image_shape: tuple[int, int],
    source_strokes: list[Stroke],
    method: str,
    quantizer: ErrorFeedbackQuantizer,
    separator_token_id: int,
    junction_tolerance: float,
    normalization_extent: float,
    min_stroke_duration: float,
    delay_between_strokes: float,
    branches: list[CenterlineBranch] | None = None,
) -> dict[str, object]:
    ordered = apply_orderer(
        method,
        source_strokes,
        junction_tolerance=junction_tolerance,
        branches=branches,
    )
    if not ordered:
        raise ValueError(f"{method} produced no output for {source_image}")
    if any(len(stroke) < 2 for stroke in ordered):
        raise ValueError(f"{method} produced a stroke with fewer than two points")

    input_stroke_count = len(source_strokes)
    output_stroke_count = len(ordered)
    branch_join_count = input_stroke_count - output_stroke_count
    if branch_join_count < 0:
        raise ValueError(
            f"{method} increased stroke count from "
            f"{input_stroke_count} to {output_stroke_count}"
        )

    lengths = [trajectory_length(stroke) for stroke in ordered]
    pen_lift_distances = [
        euclidean_distance(current[-1], following[0])
        for current, following in zip(ordered, ordered[1:])
    ]

    stroke5, _ = strokes_to_stroke5(
        ordered,
        canvas_shape=image_shape,
        normalization_extent=normalization_extent,
    )
    tokens = quantizer.encode(stroke5)

    adjacency_metrics = _compute_adjacency_metrics(
        ordered,
        branches if branches is not None else [],
        tolerance=0.0,
    )

    return {
        "source_image": str(source_image),
        "method": method,
        "input_stroke_count": input_stroke_count,
        "output_stroke_count": output_stroke_count,
        "branch_join_count": branch_join_count,
        "branch_join_rate": branch_join_count / input_stroke_count,
        "pen_lift_count": max(0, output_stroke_count - 1),
        "joinable_pen_lift_count": sum(
            distance <= junction_tolerance for distance in pen_lift_distances
        ),
        "mean_continuous_trajectory_length_px": float(fmean(lengths)),
        "median_continuous_trajectory_length_px": float(median(lengths)),
        "max_continuous_trajectory_length_px": float(max(lengths)),
        "output_point_count": sum(len(stroke) for stroke in ordered),
        "token_length": int(len(tokens)),
        "separator_token_count": int(
            np.count_nonzero(tokens == separator_token_id)
        ),
        "modeled_drawing_duration_seconds": modeled_drawing_duration(
            lengths,
            min_stroke_duration=min_stroke_duration,
            delay_between_strokes=delay_between_strokes,
        ),
        "adjacency_status": adjacency_metrics["adjacency_status"],
        "adjacency_join_count": adjacency_metrics["adjacency_join_count"],
        "adjacency_precision": adjacency_metrics["adjacency_precision"],
        "adjacency_recall": adjacency_metrics["adjacency_recall"],
        "adjacency_f1": adjacency_metrics["adjacency_f1"],
    }


def aggregate_records(
    records: list[dict[str, object]],
    methods: tuple[str, ...],
) -> dict[str, dict[str, dict[str, float | str | None]]]:
    summary: dict[str, dict[str, dict[str, float | str | None]]] = {}
    for method in methods:
        method_records = [record for record in records if record["method"] == method]
        if not method_records:
            raise ValueError(f"No records were produced for {method}")

        method_summary: dict[str, dict[str, float | str | None]] = {}
        for metric in METRICS:
            raw_values = [
                record[metric] for record in method_records if record[metric] is not None
            ]
            if not raw_values:
                method_summary[metric] = {
                    "mean": None,
                    "median": None,
                    "minimum": None,
                    "maximum": None,
                }
                continue

            if all(isinstance(v, str) for v in raw_values):
                from collections import Counter

                mode_value, _ = Counter(raw_values).most_common(1)[0]
                method_summary[metric] = {
                    "mean": mode_value,
                    "median": mode_value,
                    "minimum": mode_value,
                    "maximum": mode_value,
                }
                continue

            values = [float(v) for v in raw_values]
            method_summary[metric] = {
                "mean": float(fmean(values)),
                "median": float(median(values)),
                "minimum": float(min(values)),
                "maximum": float(max(values)),
            }
        summary[method] = method_summary
    return summary


def continuity_head_to_head(
    records: list[dict[str, object]],
    methods: tuple[str, ...],
    reference_method: str,
) -> dict[str, dict[str, dict[str, int]]]:
    images = sorted({str(record["source_image"]) for record in records})
    indexed = {
        (str(record["source_image"]), str(record["method"])): record
        for record in records
    }
    baselines = [m for m in methods if m != reference_method]
    comparisons: dict[str, dict[str, dict[str, int]]] = {}

    for metric, specification in METRICS.items():
        if specification.get("categorical"):
            continue
        direction = specification["direction"]
        metric_comparisons: dict[str, dict[str, int]] = {}
        for baseline in baselines:
            wins = ties = losses = 0
            for image in images:
                ref_record = indexed[(image, reference_method)]
                base_record = indexed[(image, baseline)]
                reference_value = ref_record[metric]
                baseline_value = base_record[metric]
                if reference_value is None or baseline_value is None:
                    continue
                reference_value = float(reference_value)
                baseline_value = float(baseline_value)
                if math.isclose(
                    reference_value,
                    baseline_value,
                    rel_tol=0.0,
                    abs_tol=1e-12,
                ):
                    ties += 1
                elif (
                    direction == "lower" and reference_value < baseline_value
                ) or (
                    direction == "higher" and reference_value > baseline_value
                ):
                    wins += 1
                else:
                    losses += 1
            metric_comparisons[baseline] = {
                "reference_wins": wins,
                "ties": ties,
                "reference_losses": losses,
            }
        comparisons[metric] = metric_comparisons
    return comparisons


def format_metric_value(metric: str, value: float | str | None) -> str:
    if value is None:
        return "null"
    if isinstance(value, str):
        return value
    if metric == "branch_join_rate":
        return f"{value:.2%}"
    if metric == "adjacency_join_count":
        return f"{int(value):,}"
    if "count" in metric or metric == "token_length":
        return f"{value:,.2f}"
    return f"{value:,.2f}"


def print_macro_means(
    summary: dict[str, dict[str, dict[str, float | None]]],
    methods: tuple[str, ...],
) -> None:
    print("\nMacro mean across evaluated sketches")
    header = f"{'Metric':<45}" + "".join(
        f"{METHOD_LABELS[m]:>15}" for m in methods
    )
    print(header)
    print("-" * (45 + 15 * len(methods)))
    for metric, specification in METRICS.items():
        values = [summary[method][metric]["mean"] for method in methods]
        line = f"{specification['label']:<45}"
        for v in values:
            if v is None:
                line += f"{'—':>15}"
            elif isinstance(v, str):
                line += f"{v:>15}"
            else:
                line += f"{v:>15.4f}"
        print(line)


def markdown_escape(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _metric_mean(
    summary: dict[str, dict[str, dict[str, Any]]],
    method: str,
    metric: str,
) -> float | str | None:

    entry = (summary.get(method) or {}).get(metric)
    if not isinstance(entry, dict):
        return None
    mean = entry.get("mean")
    if mean is None:
        return None
    if isinstance(mean, str):
        return mean
    return float(mean)


def _head_to_head_counts(
    head_to_head: dict[str, dict[str, dict[str, int]]],
    metric: str,
    baseline: str,
) -> tuple[int, int, int] | None:

    per_metric = head_to_head.get(metric)
    if not isinstance(per_metric, dict):
        return None
    comparison = per_metric.get(baseline)
    if not isinstance(comparison, dict):
        return None

    def _pick(*names: str) -> int | None:
        for name in names:
            if name in comparison:
                value = comparison[name]
                return None if value is None else int(value)
        return None

    wins = _pick("reference_wins", "continuity_wins")
    losses = _pick("reference_losses", "continuity_losses")
    ties = _pick("ties", "continuity_ties")
    if wins is None or losses is None:
        return None
    return wins, (0 if ties is None else ties), losses


def write_markdown_summary(
    path: Path,
    report: dict[str, object],
) -> None:
    configuration = report["configuration"]
    summary = report["summary"]
    head_to_head = report["continuity_head_to_head"]

    lines = [
        "# Stroke-Ordering Quantitative Evaluation",
        "",
        "## Evaluation configuration",
        "",
        "| Setting | Value |",
        "|---|---|",
    ]
    configuration_rows = (
        ("Images evaluated", report["images_evaluated"]),
        ("Sketch directory", configuration["sketches_dir"]),
        ("Codebook", configuration["codebook"]),
        ("RDP epsilon", configuration["epsilon"]),
        ("Vectorizer", configuration["vectorizer"]),
        ("Threshold profile", configuration["threshold_profile"]),
        ("Junction tolerance", f"{configuration['junction_tolerance_px']} px"),
        ("Normalization extent", configuration["normalization_extent"]),
        ("Sampling seed", configuration["seed"]),
    )
    for label, value in configuration_rows:
        lines.append(f"| {label} | {markdown_escape(value)} |")

    lines.extend(
        [
            "",
            "## Macro means",
            "",
            (
                "Bold values are best according to the declared metric direction. "
                "All methods used the same vectorized input."
            ),
            "",
            f"| Metric | Better | {' | '.join(METHOD_LABELS[m] for m in configuration['methods'])} |",
            "|---|---:|" + "---:|" * len(configuration["methods"]),
        ]
    )

    methods = tuple(configuration["methods"])
    for metric, specification in METRICS.items():
        values: dict[str, float | str | None] = {}
        for method in methods:
            mean = _metric_mean(summary, method, metric)
            values[method] = mean

        if any(isinstance(v, str) for v in values.values() if v is not None):
            cells = []
            for method in methods:
                value = values[method]
                cells.append(format_metric_value(metric, value))
            lines.append(
                f"| {specification['label']} | {specification['direction'].title()} | "
                + " | ".join(cells)
                + " |"
            )
            continue

        valid_values = {m: v for m, v in values.items() if v is not None}
        best = (
            min(valid_values.values())
            if specification["direction"] == "lower" and valid_values
            else max(valid_values.values())
            if valid_values
            else None
        )
        cells = []
        for method in methods:
            value = values[method]
            rendered = format_metric_value(metric, value)
            if value is not None and best is not None and math.isclose(value, best, rel_tol=0.0, abs_tol=1e-12):
                rendered = f"**{rendered}**"
            cells.append(rendered)
        lines.append(
            f"| {specification['label']} | {specification['direction'].title()} | "
            + " | ".join(cells)
            + " |"
        )

    reference_method = configuration["reference_method"]
    baselines = [m for m in methods if m != reference_method]
    lines.extend(
        [
            "",
            f"## {METHOD_LABELS[reference_method]} head-to-head",
            "",
            f"Wins and losses are counted per sketch from {METHOD_LABELS[reference_method]}'s perspective.",
            "",
            "| Metric | Baseline | Wins | Ties | Losses |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for metric, specification in METRICS.items():
        if specification.get("categorical"):
            continue
        for baseline in baselines:
            counts = _head_to_head_counts(head_to_head, metric, baseline)
            if counts is None:
                lines.append(
                    f"| {specification['label']} | {METHOD_LABELS[baseline]} | — | — | — |"
                )
                continue
            wins, ties, losses = counts
            lines.append(
                f"| {specification['label']} | {METHOD_LABELS[baseline]} | "
                f"{wins} | {ties} | {losses} |"
            )

    skipped = report["skipped_images"]
    if skipped:
        lines.extend(
            [
                "",
                "## Skipped images",
                "",
                "| Image | Reason |",
                "|---|---|",
            ]
        )
        for item in skipped:
            lines.append(
                f"| {markdown_escape(item['source_image'])} | "
                f"{markdown_escape(item['reason'])} |"
            )

    lines.extend(
        [
            "",
            "## Evidence files",
            "",
            f"- Complete JSON report: `{configuration['json_output']}`",
            f"- This Markdown summary: `{configuration['markdown_output']}`",
            "",
        ]
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    markdown_output = args.markdown_output or args.output.with_suffix(".md")
    if args.output.resolve() == markdown_output.resolve():
        raise ValueError("JSON and Markdown output paths must be different")

    image_paths = select_images(
        args.sketches_dir,
        samples=args.samples,
        seed=args.seed,
    )

    if not args.codebook.is_file():
        raise FileNotFoundError(f"Codebook not found: {args.codebook}")
    codebook = np.load(args.codebook, allow_pickle=False)
    quantizer = ErrorFeedbackQuantizer(codebook)
    separator_token_id = len(codebook) + 1

    records: list[dict[str, object]] = []
    skipped: list[dict[str, str]] = []

    for image_index, image_path in enumerate(image_paths, start=1):
        print(
            f"[{image_index:>3}/{len(image_paths)}] {image_path.name}",
            flush=True,
        )
        image = read_grayscale_image(image_path)
        branches, _ = vectorize_image_with_stats(
            image_path,
            epsilon=args.epsilon,
            method="centerline",
            threshold_profile=args.threshold_profile,
            structured=True,
        )
        source_strokes = [list(b.points) for b in branches if len(b.points) >= 2]
        source_strokes = [list(stroke) for stroke in source_strokes if len(stroke) >= 2]
        if not source_strokes:
            skipped.append(
                {
                    "source_image": str(image_path),
                    "reason": "centerline vectorization produced no valid strokes",
                }
            )
            continue

        for method in args.methods:
            records.append(
                evaluate_method(
                    source_image=image_path,
                    image_shape=image.shape,
                    source_strokes=source_strokes,
                    method=method,
                    quantizer=quantizer,
                    separator_token_id=separator_token_id,
                    junction_tolerance=args.junction_tolerance,
                    normalization_extent=args.normalization_extent,
                    min_stroke_duration=args.min_stroke_duration,
                    delay_between_strokes=args.delay_between_strokes,
                    branches=branches,
                )
            )

    if not records:
        raise RuntimeError("No non-empty sketches were available for evaluation")

    methods = tuple(args.methods)
    summary = aggregate_records(records, methods)
    head_to_head = continuity_head_to_head(records, methods, args.reference_method)
    configuration = {
        "sketches_dir": str(args.sketches_dir),
        "codebook": str(args.codebook),
        "json_output": str(args.output),
        "markdown_output": str(markdown_output),
        "requested_samples": args.samples,
        "seed": args.seed,
        "epsilon": args.epsilon,
        "vectorizer": "centerline",
        "threshold_profile": args.threshold_profile,
        "junction_tolerance_px": args.junction_tolerance,
        "normalization_extent": args.normalization_extent,
        "min_stroke_duration_seconds": args.min_stroke_duration,
        "delay_between_strokes_seconds": args.delay_between_strokes,
        "methods": list(methods),
        "reference_method": args.reference_method,
    }
    report = {
        "configuration": configuration,
        "metric_definitions": METRICS,
        "images_evaluated": len(records) // len(methods),
        "skipped_images": skipped,
        "summary": summary,
        "continuity_head_to_head": head_to_head,
        "per_sketch": records,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    write_markdown_summary(markdown_output, report)

    print_macro_means(summary, methods)
    print(f"\nJSON evidence:     {args.output}")
    print(f"Markdown summary: {markdown_output}")


if __name__ == "__main__":
    main()