"""Edge construction for the identity graph.

Two edge families are produced.

Deterministic edges link any two devices that share a strong anchor
(hashed email or account id). These get confidence 1.0; collision risk
is negligible for properly normalized hashed identifiers.

Probabilistic edges link device pairs whose passive signals (IP,
user-agent, fingerprint, timing, geo) overlap above a configurable
threshold. Candidate pairs are first narrowed with a blocking pass on
IP and user-agent prefix; the per-pair similarity vector then feeds
the logistic confidence model.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from .minhash import LSH, MinHash
from .scoring import FEATURE_ORDER, LogisticConfidenceModel


@dataclass
class DeviceProfile:
    device_id: str
    ips: Set[str]
    user_agents: Set[str]
    fingerprint_tokens: Set[str]
    email_hashes: Set[str]
    account_ids: Set[str]
    timestamps: np.ndarray
    languages: Set[str]
    geo_regions: Set[str]


def _build_profiles(events: pd.DataFrame) -> Dict[str, DeviceProfile]:
    """Collapse events into per-device profiles."""
    grouped = events.groupby("device_id", sort=False)
    profiles: Dict[str, DeviceProfile] = {}
    for device_id, frame in grouped:
        fp_tokens: Set[str] = set()
        for tokens in frame["fingerprint_tokens"]:
            fp_tokens.update(tokens)
        emails = {
            e for e in frame["email_hash"].dropna().tolist() if e
        }
        accounts = {
            a for a in frame["account_id"].dropna().tolist() if a
        }
        ts = pd.to_datetime(frame["timestamp"]).astype("int64").to_numpy() // 10**9
        profiles[str(device_id)] = DeviceProfile(
            device_id=str(device_id),
            ips=set(frame["ip"].dropna().astype(str).tolist()),
            user_agents=set(frame["user_agent"].dropna().astype(str).tolist()),
            fingerprint_tokens=fp_tokens,
            email_hashes=emails,
            account_ids=accounts,
            timestamps=ts,
            languages=set(frame["language"].dropna().astype(str).tolist()),
            geo_regions=set(frame["geo_region"].dropna().astype(str).tolist()),
        )
    return profiles


def deterministic_edges(events: pd.DataFrame) -> pd.DataFrame:
    """Return device-pair edges joined by hashed email or account id.

    Each edge carries ``confidence=1.0`` and ``method="deterministic"``
    plus a ``reason`` column naming the matching anchor type.
    """
    rows: List[Dict[str, object]] = []
    seen: Set[Tuple[str, str, str]] = set()

    for anchor_col, reason in (("email_hash", "hashed_email"), ("account_id", "account_id")):
        sub = events[[anchor_col, "device_id"]].dropna()
        if sub.empty:
            continue
        grouped = sub.groupby(anchor_col)["device_id"].apply(
            lambda s: sorted(set(s.astype(str).tolist()))
        )
        for anchor_value, devices in grouped.items():
            if len(devices) < 2:
                continue
            for i in range(len(devices)):
                for j in range(i + 1, len(devices)):
                    a, b = devices[i], devices[j]
                    if a == b:
                        continue
                    key = (a, b, reason) if a < b else (b, a, reason)
                    if key in seen:
                        continue
                    seen.add(key)
                    rows.append(
                        {
                            "device_a": key[0],
                            "device_b": key[1],
                            "confidence": 1.0,
                            "method": "deterministic",
                            "reason": reason,
                        }
                    )

    return pd.DataFrame(
        rows,
        columns=["device_a", "device_b", "confidence", "method", "reason"],
    )


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def _ua_similarity(a: Set[str], b: Set[str]) -> float:
    """Char-trigram Jaccard over the most frequent UA in each set."""
    if not a or not b:
        return 0.0
    ua_a = next(iter(a))
    ua_b = next(iter(b))
    if ua_a == ua_b:
        return 1.0
    tri_a = {ua_a[i : i + 3] for i in range(max(0, len(ua_a) - 2))}
    tri_b = {ua_b[i : i + 3] for i in range(max(0, len(ua_b) - 2))}
    return _jaccard(tri_a, tri_b)


def _timing_cooccurrence(ts_a: np.ndarray, ts_b: np.ndarray, window_minutes: int = 60) -> float:
    """Fraction of (a-event, nearest-b-event) pairs within ``window``."""
    if ts_a.size == 0 or ts_b.size == 0:
        return 0.0
    window_s = window_minutes * 60
    ts_b_sorted = np.sort(ts_b)
    idx = np.searchsorted(ts_b_sorted, ts_a)
    hits = 0
    for i, pos in enumerate(idx):
        candidates = []
        if pos < ts_b_sorted.size:
            candidates.append(ts_b_sorted[pos])
        if pos > 0:
            candidates.append(ts_b_sorted[pos - 1])
        if not candidates:
            continue
        if min(abs(int(c) - int(ts_a[i])) for c in candidates) <= window_s:
            hits += 1
    return hits / ts_a.size


def _pair_features(p_a: DeviceProfile, p_b: DeviceProfile) -> Dict[str, float]:
    return {
        "ip_overlap": _jaccard(p_a.ips, p_b.ips),
        "ua_similarity": _ua_similarity(p_a.user_agents, p_b.user_agents),
        "fingerprint_jaccard": _jaccard(p_a.fingerprint_tokens, p_b.fingerprint_tokens),
        "timing_cooccurrence": _timing_cooccurrence(p_a.timestamps, p_b.timestamps),
        "geo_overlap": _jaccard(p_a.geo_regions | p_a.languages, p_b.geo_regions | p_b.languages),
    }


def _blocking_pairs(
    profiles: Dict[str, DeviceProfile],
    num_perm: int = 128,
    num_bands: int = 32,
    seed: int = 0,
) -> Set[Tuple[str, str]]:
    """Generate candidate pairs using LSH on fingerprint shingles
    and direct blocking on shared IP."""
    mh = MinHash(num_perm=num_perm, seed=seed)
    lsh = LSH(num_perm=num_perm, num_bands=num_bands)
    for device_id, profile in profiles.items():
        signature = mh.signature(profile.fingerprint_tokens)
        lsh.insert(device_id, signature)

    pairs = lsh.candidate_pairs()

    # IP blocking: any two devices sharing at least one IP are candidates.
    ip_index: Dict[str, List[str]] = defaultdict(list)
    for device_id, profile in profiles.items():
        for ip in profile.ips:
            ip_index[ip].append(device_id)
    for ip, devices in ip_index.items():
        if len(devices) < 2:
            continue
        devices = sorted(set(devices))
        # Cap the bucket size: very large shared IPs (carrier NAT)
        # would otherwise explode the candidate set.
        if len(devices) > 50:
            continue
        for i in range(len(devices)):
            for j in range(i + 1, len(devices)):
                a, b = devices[i], devices[j]
                if a < b:
                    pairs.add((a, b))
                else:
                    pairs.add((b, a))
    return pairs


def probabilistic_edges(
    events: pd.DataFrame,
    threshold: float = 0.7,
    model: Optional[LogisticConfidenceModel] = None,
    num_perm: int = 128,
    num_bands: int = 32,
    seed: int = 0,
    return_all_scored: bool = False,
) -> pd.DataFrame:
    """Return probabilistic device-pair edges above ``threshold``.

    Parameters
    ----------
    events : DataFrame
        Output of ``generate_clickstream`` (or any equivalent frame
        with the same schema).
    threshold : float
        Minimum confidence; edges below this are pruned.
    model : LogisticConfidenceModel, optional
        Pretrained scorer; defaults to a hand-tuned model.
    num_perm, num_bands : int
        MinHash signature length and LSH band count.
    seed : int
        RNG seed for the MinHash signatures.
    return_all_scored : bool
        If True, return all scored candidate pairs (useful for ROC
        analysis); else return only those above threshold.
    """
    if model is None:
        model = LogisticConfidenceModel.from_weights()

    profiles = _build_profiles(events)
    if len(profiles) < 2:
        return pd.DataFrame(
            columns=["device_a", "device_b", "confidence", "method"] + list(FEATURE_ORDER)
        )

    candidate_pairs = _blocking_pairs(
        profiles, num_perm=num_perm, num_bands=num_bands, seed=seed
    )

    feature_rows: List[Dict[str, object]] = []
    for a, b in candidate_pairs:
        if a == b:
            continue
        features = _pair_features(profiles[a], profiles[b])
        feature_rows.append({"device_a": a, "device_b": b, **features})

    if not feature_rows:
        return pd.DataFrame(
            columns=["device_a", "device_b", "confidence", "method"] + list(FEATURE_ORDER)
        )

    features_df = pd.DataFrame(feature_rows)
    scores = model.predict_proba(features_df[list(FEATURE_ORDER)])
    features_df["confidence"] = scores
    features_df["method"] = "probabilistic"

    if return_all_scored:
        out = features_df
    else:
        out = features_df[features_df["confidence"] >= threshold].copy()

    cols = ["device_a", "device_b", "confidence", "method"] + list(FEATURE_ORDER)
    return out[cols].reset_index(drop=True)


def fingerprint_similarity(
    a: Iterable[str], b: Iterable[str], num_perm: int = 128, seed: int = 0
) -> float:
    """MinHash Jaccard estimate between two fingerprint token sets."""
    mh = MinHash(num_perm=num_perm, seed=seed)
    return MinHash.jaccard(mh.signature(a), mh.signature(b))


__all__ = [
    "deterministic_edges",
    "probabilistic_edges",
    "fingerprint_similarity",
    "DeviceProfile",
]
