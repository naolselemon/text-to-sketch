"""Unit tests for the quantitative ordering evaluator and visualizer."""

from __future__ import annotations

import copy
import unittest

from metrics.preprocessing.evaluate_ordering_quantitative import (
    METRICS,
    _to_centerline_branches,
    apply_orderer,
    aggregate_records,
    continuity_head_to_head,
)
from metrics.preprocessing.visualize_ordering_quantitative import (
    active_baselines,
    active_methods,
    reference_method_for,
)
from pipeline.vectorization import CenterlineBranch


class OrderingQuantitativeEvaluatorTest(unittest.TestCase):
    """Tests for evaluate_ordering_quantitative.py apply_orderer behavior."""

    def setUp(self) -> None:
        self.strokes = [
            [(0, 0), (10, 0), (20, 0)],
            [(0, 10), (10, 10), (20, 10)],
            [(30, 0), (30, 10), (30, 20)],
        ]
        self.branches = [
            CenterlineBranch(
                branch_id=i,
                points=list(s),
                start_node_id=i * 2,
                end_node_id=i * 2 + 1,
                component_id=0,
                is_loop=False,
            )
            for i, s in enumerate(self.strokes)
        ]

    def test_to_centerline_branches_wraps_strokes(self) -> None:
        branches = _to_centerline_branches(self.strokes)
        self.assertEqual(len(branches), 3)
        for i, branch in enumerate(branches):
            self.assertIsInstance(branch, CenterlineBranch)
            self.assertEqual(branch.points, self.strokes[i])
            self.assertEqual(branch.branch_id, i)

    def test_continuity_topology_receives_branches(self) -> None:
        ordered = apply_orderer(
            "continuity_topology",
            self.strokes,
            branches=self.branches,
            junction_tolerance=2.0,
        )
        self.assertGreater(len(ordered), 0)

    def test_continuity_greedy_receives_coordinate_only_strokes(self) -> None:
        ordered = apply_orderer(
            "continuity_greedy",
            self.strokes,
            branches=self.branches,
            junction_tolerance=2.0,
        )
        self.assertGreater(len(ordered), 0)

    def test_apply_orderer_does_not_mutate_inputs(self) -> None:
        strokes_copy = copy.deepcopy(self.strokes)
        branches_copy = copy.deepcopy(self.branches)

        apply_orderer(
            "continuity_topology",
            self.strokes,
            branches=self.branches,
            junction_tolerance=2.0,
        )
        apply_orderer(
            "continuity_greedy",
            self.strokes,
            branches=self.branches,
            junction_tolerance=2.0,
        )

        self.assertEqual(self.strokes, strokes_copy)
        self.assertEqual(self.branches, branches_copy)

    def test_continuity_topology_and_greedy_produce_different_output(self) -> None:
        topo = apply_orderer(
            "continuity_topology",
            self.strokes,
            branches=self.branches,
            junction_tolerance=2.0,
        )
        greedy = apply_orderer(
            "continuity_greedy",
            self.strokes,
            branches=self.branches,
            junction_tolerance=2.0,
        )
        self.assertNotEqual(topo, greedy)


class AggregateRecordsTest(unittest.TestCase):
    """Tests for aggregate_records with dynamic method selection."""

    def _synthetic_records(self, methods):
        records = []
        for image_idx in range(3):
            for method in methods:
                records.append(
                    {
                        "source_image": f"image_{image_idx}.png",
                        "method": method,
                        "input_stroke_count": 3,
                        "output_stroke_count": 2,
                        "branch_join_count": 1,
                        "branch_join_rate": 1 / 3,
                        "pen_lift_count": 1,
                        "joinable_pen_lift_count": 0,
                        "mean_continuous_trajectory_length_px": 50.0
                        + image_idx * 10,
                        "median_continuous_trajectory_length_px": 45.0
                        + image_idx * 10,
                        "max_continuous_trajectory_length_px": 60.0
                        + image_idx * 10,
                        "output_point_count": 9,
                        "token_length": 20 + image_idx,
                        "separator_token_count": 1,
                        "modeled_drawing_duration_seconds": 2.0 + image_idx * 0.1,
                    }
                )
        return records

    def test_aggregate_records_subset_excludes_outer_to_inner(self) -> None:
        methods = (
            "continuity_greedy",
            "continuity_topology",
            "directional_bias",
            "nn_greedy",
            "tsp",
        )
        records = self._synthetic_records(methods)
        summary = aggregate_records(records, methods)
        self.assertEqual(set(summary.keys()), set(methods))
        for method in methods:
            for metric in METRICS:
                self.assertIn(metric, summary[method])
                for stat in ("mean", "median", "minimum", "maximum"):
                    self.assertIn(stat, summary[method][metric])


class ContinuityHeadToHeadTest(unittest.TestCase):
    """Tests for continuity_head_to_head with dynamic reference method."""

    def _synthetic_records(self, methods, reference_method):
        records = []
        for image_idx in range(3):
            for method in methods:
                stroke_count = 1 if method == reference_method else 2
                records.append(
                    {
                        "source_image": f"image_{image_idx}.png",
                        "method": method,
                        "input_stroke_count": 3,
                        "output_stroke_count": stroke_count,
                        "branch_join_count": 3 - stroke_count,
                        "branch_join_rate": (3 - stroke_count) / 3,
                        "pen_lift_count": stroke_count - 1,
                        "joinable_pen_lift_count": 0,
                        "mean_continuous_trajectory_length_px": 50.0,
                        "median_continuous_trajectory_length_px": 45.0,
                        "max_continuous_trajectory_length_px": 60.0,
                        "output_point_count": 9,
                        "token_length": 20,
                        "separator_token_count": 1,
                        "modeled_drawing_duration_seconds": 2.0,
                    }
                )
        return records

    def test_head_to_head_uses_reference_method(self) -> None:
        methods = (
            "continuity_greedy",
            "continuity_topology",
            "directional_bias",
            "nn_greedy",
            "tsp",
        )
        reference_method = "continuity_topology"
        records = self._synthetic_records(methods, reference_method)
        comparisons = continuity_head_to_head(records, methods, reference_method)

        baselines = [m for m in methods if m != reference_method]
        for metric in METRICS:
            for baseline in baselines:
                self.assertIn(baseline, comparisons[metric])
                comparison = comparisons[metric][baseline]
                self.assertIn("reference_wins", comparison)
                self.assertIn("ties", comparison)
                self.assertIn("reference_losses", comparison)
                total = (
                    comparison["reference_wins"]
                    + comparison["ties"]
                    + comparison["reference_losses"]
                )
                self.assertEqual(total, 3)

    def test_head_to_head_does_not_compare_reference_to_itself(self) -> None:
        methods = (
            "continuity_greedy",
            "continuity_topology",
            "directional_bias",
            "nn_greedy",
            "tsp",
        )
        reference_method = "continuity_topology"
        records = self._synthetic_records(methods, reference_method)
        comparisons = continuity_head_to_head(records, methods, reference_method)

        baselines = [m for m in methods if m != reference_method]
        for metric in METRICS:
            self.assertEqual(set(comparisons[metric].keys()), set(baselines))


class VisualizerDynamicMethodsTest(unittest.TestCase):
    """Tests for visualize_ordering_quantitative.py dynamic method handling."""

    def test_active_methods_from_configuration(self) -> None:
        report = {
            "configuration": {
                "methods": ["continuity_greedy", "continuity_topology", "tsp"]
            }
        }
        methods = active_methods(report)
        self.assertEqual(methods, ("continuity_greedy", "continuity_topology", "tsp"))

    def test_active_methods_fallback_for_older_reports(self) -> None:
        report = {"configuration": {}}
        methods = active_methods(report)
        self.assertEqual(
            methods,
            (
                "continuity_greedy",
                "continuity_topology",
                "outer_to_inner",
                "directional_bias",
                "nn_greedy",
                "tsp",
            ),
        )

    def test_reference_method_from_configuration(self) -> None:
        methods = ("continuity_greedy", "continuity_topology", "tsp")
        report = {
            "configuration": {
                "methods": list(methods),
                "reference_method": "continuity_topology",
            }
        }
        ref = reference_method_for(report, methods)
        self.assertEqual(ref, "continuity_topology")

    def test_reference_method_falls_back_to_continuity_topology(self) -> None:
        methods = ("continuity_greedy", "continuity_topology", "tsp")
        report = {"configuration": {"methods": list(methods)}}
        ref = reference_method_for(report, methods)
        self.assertEqual(ref, "continuity_topology")

    def test_active_baselines_excludes_reference(self) -> None:
        methods = ("continuity_greedy", "continuity_topology", "tsp")
        report = {
            "configuration": {
                "methods": list(methods),
                "reference_method": "continuity_topology",
            }
        }
        baselines = active_baselines(report, methods)
        self.assertEqual(baselines, ("continuity_greedy", "tsp"))
        self.assertNotIn("continuity_topology", baselines)


if __name__ == "__main__":
    unittest.main()
