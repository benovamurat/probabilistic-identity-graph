"""End-to-end resolver tests on synthetic data."""

from __future__ import annotations

import pandas as pd
import pytest

from probabilistic_identity_graph import (
    IdentityResolver,
    evaluate_resolution,
    generate_clickstream,
)


def _device_truth(events: pd.DataFrame, ground_truth: pd.Series) -> dict:
    return (
        events.assign(_truth=events["event_id"].map(ground_truth))
        .drop_duplicates("device_id")
        .set_index("device_id")["_truth"]
        .to_dict()
    )


def test_resolver_precision_above_threshold():
    events, ground_truth = generate_clickstream(
        n_users=300,
        n_devices=700,
        household_share=0.15,
        mobile_ip_drift=0.2,
        login_share=0.25,
        events_per_device_mean=5.0,
        seed=3,
    )
    truth = _device_truth(events, ground_truth)
    resolver = IdentityResolver(
        events,
        min_confidence=0.82,
        probabilistic_threshold=0.6,
        seed=3,
    ).build()
    clusters = resolver.resolve()
    report = evaluate_resolution(clusters, truth)
    assert report.precision > 0.85, f"precision was {report.precision:.3f}"
    # Sanity bounds.
    assert 0.0 <= report.recall <= 1.0
    assert 0.0 <= report.adjusted_rand_index <= 1.0


def test_resolver_higher_threshold_raises_precision():
    events, ground_truth = generate_clickstream(
        n_users=250,
        n_devices=600,
        household_share=0.25,
        mobile_ip_drift=0.25,
        login_share=0.18,
        events_per_device_mean=4.6,
        seed=9,
    )
    truth = _device_truth(events, ground_truth)
    resolver = IdentityResolver(
        events, min_confidence=0.6, probabilistic_threshold=0.5, seed=9
    ).build()
    low = evaluate_resolution(resolver.resolve(min_confidence=0.6), truth)
    high = evaluate_resolution(resolver.resolve(min_confidence=0.92), truth)
    # Tighter threshold should not decrease precision and should not
    # increase recall.
    assert high.precision + 1e-9 >= low.precision
    assert high.recall <= low.recall + 1e-9


def test_resolver_event_assignments_align():
    events, ground_truth = generate_clickstream(
        n_users=120, n_devices=260, seed=5
    )
    resolver = IdentityResolver(events, seed=5).build()
    assignments = resolver.event_assignments()
    assert len(assignments) == len(events)
    assert assignments.isna().sum() == 0


def test_resolver_validates_required_columns():
    events, _ = generate_clickstream(n_users=20, n_devices=40, seed=1)
    bad = events.drop(columns=["fingerprint_tokens"])
    with pytest.raises(ValueError):
        IdentityResolver(bad)
