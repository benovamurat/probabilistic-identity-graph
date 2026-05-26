"""Tests for the MinHash + LSH implementation."""

from __future__ import annotations

import numpy as np
import pytest

from probabilistic_identity_graph.minhash import (
    LSH,
    MinHash,
    minhash_jaccard,
    shingles,
)


def true_jaccard(a, b):
    a, b = set(a), set(b)
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def test_minhash_identical_sets():
    mh = MinHash(num_perm=64, seed=42)
    tokens = ["alpha", "beta", "gamma", "delta", "epsilon"]
    sig_a = mh.signature(tokens)
    sig_b = mh.signature(tokens)
    assert np.all(sig_a == sig_b)
    assert MinHash.jaccard(sig_a, sig_b) == 1.0


def test_minhash_disjoint_sets():
    mh = MinHash(num_perm=128, seed=0)
    a = [f"a_{i}" for i in range(50)]
    b = [f"b_{i}" for i in range(50)]
    est = MinHash.jaccard(mh.signature(a), mh.signature(b))
    assert est <= 0.05


def test_minhash_estimates_jaccard():
    rng = np.random.default_rng(123)
    universe = [f"tok_{i}" for i in range(200)]
    for trial in range(8):
        a_size = int(rng.integers(40, 120))
        a = list(rng.choice(universe, size=a_size, replace=False))
        overlap = int(rng.integers(10, min(a_size, 80)))
        rest = [t for t in universe if t not in a]
        b_extra = list(rng.choice(rest, size=80 - overlap, replace=False))
        b = list(rng.choice(a, size=overlap, replace=False)) + b_extra

        truth = true_jaccard(a, b)
        est = minhash_jaccard(a, b, num_perm=256, seed=trial)
        assert abs(est - truth) < 0.10, (
            f"MinHash estimate {est:.3f} not within tolerance of true {truth:.3f}"
        )


def test_lsh_recall_for_similar_pairs():
    mh = MinHash(num_perm=128, seed=7)
    lsh = LSH(num_perm=128, num_bands=32)
    rng = np.random.default_rng(7)
    base = [f"t_{i}" for i in range(80)]

    # Build 30 sets; pairs (2k, 2k+1) are near-duplicates.
    sigs = {}
    for k in range(15):
        a = list(base)
        replace = list(rng.choice(80, size=8, replace=False))
        b = list(base)
        for r in replace:
            b[r] = f"x_{r}_{k}"
        sigs[f"a_{k}"] = mh.signature(a)
        sigs[f"b_{k}"] = mh.signature(b)
    for key, sig in sigs.items():
        lsh.insert(key, sig)

    pairs = lsh.candidate_pairs()
    expected = {
        tuple(sorted([f"a_{k}", f"b_{k}"])) for k in range(15)
    }
    found = expected & pairs
    assert len(found) >= 14, f"LSH should recover near-duplicate pairs, got {len(found)}/15"


def test_lsh_invalid_band_config_raises():
    with pytest.raises(ValueError):
        LSH(num_perm=128, num_bands=30)  # 128 not divisible by 30


def test_shingles_basic():
    assert shingles("abcdef", k=3) == {"abc", "bcd", "cde", "def"}
    assert shingles("", k=3) == set()
    assert shingles(None, k=3) == set()


def test_signature_length_validation():
    lsh = LSH(num_perm=64, num_bands=8)
    sig = np.zeros(48, dtype=np.int64)
    with pytest.raises(ValueError):
        lsh.insert("x", sig)
