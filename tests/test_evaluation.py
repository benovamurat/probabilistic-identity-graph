"""Tests for the evaluation metrics."""

from __future__ import annotations

import pandas as pd
import pytest

from probabilistic_identity_graph.evaluation import (
    evaluate_resolution,
    pair_precision_recall,
    threshold_sweep,
)


def test_perfect_prediction():
    truth = {"d1": "u1", "d2": "u1", "d3": "u2", "d4": "u3"}
    pred = {"d1": "p0", "d2": "p0", "d3": "p1", "d4": "p2"}
    report = evaluate_resolution(pred, truth)
    assert report.precision == 1.0
    assert report.recall == 1.0
    assert report.f1 == 1.0
    assert report.adjusted_rand_index == 1.0


def test_all_singletons_no_recall():
    truth = {"d1": "u1", "d2": "u1", "d3": "u2", "d4": "u2"}
    pred = {"d1": "p0", "d2": "p1", "d3": "p2", "d4": "p3"}
    report = evaluate_resolution(pred, truth)
    # No pairs predicted: precision is the 0/0 convention (0.0).
    assert report.recall == 0.0
    assert report.precision == 0.0


def test_over_merge_drops_precision():
    truth = {"d1": "u1", "d2": "u1", "d3": "u2", "d4": "u2"}
    pred = {"d1": "p0", "d2": "p0", "d3": "p0", "d4": "p0"}
    report = evaluate_resolution(pred, truth)
    # 6 predicted pairs, 2 are correct (u1 pair + u2 pair).
    assert report.true_positive_pairs == 2
    assert report.false_positive_pairs == 4
    assert report.precision == pytest.approx(2 / 6)
    assert report.recall == 1.0


def test_pair_precision_recall_handles_disjoint_keys():
    pred = {"a": "p0"}
    truth = {"b": "u1"}
    out = pair_precision_recall(pred, truth)
    assert out["precision"] == 0.0
    assert out["recall"] == 0.0
    assert out["f1"] == 0.0


def test_threshold_sweep_monotonic_in_precision():
    edges = pd.DataFrame(
        [
            {"device_a": "d1", "device_b": "d2", "confidence": 0.95},
            {"device_a": "d3", "device_b": "d4", "confidence": 0.6},
            {"device_a": "d5", "device_b": "d6", "confidence": 0.4},
        ]
    )
    devices = [f"d{i}" for i in range(1, 7)]
    truth = {
        "d1": "u1", "d2": "u1",  # correct merge
        "d3": "u2", "d4": "u3",  # wrong merge at low threshold
        "d5": "u4", "d6": "u5",
    }
    # Restrict the sweep to thresholds where at least one edge remains;
    # above the largest confidence the prediction is empty and the
    # 0/0 precision convention is 0.0, which would (correctly) break
    # the monotonicity check.
    sweep = threshold_sweep(
        edges, devices=devices, device_truth=truth,
        thresholds=(0.3, 0.5, 0.7, 0.92),
    )
    # As threshold rises we drop the wrong merge, precision should not decrease.
    precs = sweep["precision"].tolist()
    assert precs == sorted(precs)
    # And the wrong merge is removed by the 0.7 threshold step.
    assert sweep.loc[sweep["threshold"] == 0.7, "precision"].iloc[0] == 1.0
