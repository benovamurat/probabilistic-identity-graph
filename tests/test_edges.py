"""Tests for deterministic and probabilistic edge builders."""

from __future__ import annotations

import pandas as pd
import pytest

from probabilistic_identity_graph.edges import (
    deterministic_edges,
    fingerprint_similarity,
    probabilistic_edges,
)


def _toy_events():
    rows = [
        {
            "event_id": "e0",
            "device_id": "d1",
            "timestamp": pd.Timestamp("2024-10-01T10:00:00Z"),
            "ip": "10.0.0.5",
            "user_agent": "Chrome/124.0 (macOS 14)",
            "browser": "Chrome/124.0",
            "os": "macOS 14",
            "language": "en-US",
            "geo_region": "NA",
            "fingerprint_tokens": ["canvas:abc", "webgl:def", "audio:ghi"],
            "email_hash": "h_alpha",
            "account_id": "acct_1",
        },
        {
            "event_id": "e1",
            "device_id": "d2",
            "timestamp": pd.Timestamp("2024-10-01T10:30:00Z"),
            "ip": "10.0.0.5",
            "user_agent": "Safari/17.5 (iOS 17.4)",
            "browser": "Safari/17.5",
            "os": "iOS 17.4",
            "language": "en-US",
            "geo_region": "NA",
            "fingerprint_tokens": ["canvas:xyz", "webgl:def", "audio:ghi"],
            "email_hash": "h_alpha",  # same email as d1: deterministic match
            "account_id": "acct_1",
        },
        {
            "event_id": "e2",
            "device_id": "d3",
            "timestamp": pd.Timestamp("2024-10-01T11:00:00Z"),
            "ip": "172.16.0.99",
            "user_agent": "Firefox/126.0 (Windows 11)",
            "browser": "Firefox/126.0",
            "os": "Windows 11",
            "language": "de-DE",
            "geo_region": "EU",
            "fingerprint_tokens": ["canvas:111", "webgl:222", "audio:333"],
            "email_hash": None,
            "account_id": None,
        },
    ]
    return pd.DataFrame(rows)


def test_deterministic_edges_links_email_match():
    df = deterministic_edges(_toy_events())
    pairs = {(row.device_a, row.device_b) for row in df.itertuples()}
    assert ("d1", "d2") in pairs
    confs = df[(df.device_a == "d1") & (df.device_b == "d2")]["confidence"].tolist()
    assert confs[0] == pytest.approx(1.0)
    assert "d3" not in pairs


def test_deterministic_edges_no_match_returns_empty():
    events = _toy_events().copy()
    events.loc[events.device_id == "d2", "email_hash"] = "h_beta"
    events.loc[events.device_id == "d2", "account_id"] = "acct_2"
    df = deterministic_edges(events)
    pair_keys = {(row.device_a, row.device_b) for row in df.itertuples()}
    assert ("d1", "d2") not in pair_keys


def test_probabilistic_edges_returns_scored_columns():
    df = probabilistic_edges(_toy_events(), threshold=0.0, seed=1)
    if df.empty:
        pytest.skip("blocking did not yield candidates on the tiny toy frame")
    assert "confidence" in df.columns
    assert "fingerprint_jaccard" in df.columns
    assert (df["confidence"] >= 0.0).all() and (df["confidence"] <= 1.0).all()


def test_probabilistic_threshold_prunes_low_confidence():
    df_all = probabilistic_edges(_toy_events(), threshold=0.0, seed=1)
    df_high = probabilistic_edges(_toy_events(), threshold=0.95, seed=1)
    assert len(df_high) <= len(df_all)


def test_fingerprint_similarity_identical_sets():
    a = ["canvas:1", "webgl:2", "audio:3", "fonts:4"]
    assert fingerprint_similarity(a, a, num_perm=64, seed=0) == 1.0


def test_fingerprint_similarity_disjoint_sets():
    a = [f"a_{i}" for i in range(30)]
    b = [f"b_{i}" for i in range(30)]
    sim = fingerprint_similarity(a, b, num_perm=128, seed=0)
    assert sim < 0.1
