"""Probabilistic identity graph: cross-device resolution from clickstream events.

Reference article:
    https://productphilosophy.com/articles/identity-resolution-cookieless-probabilistic
"""

from .data import ClickstreamConfig, generate_clickstream
from .edges import (
    deterministic_edges,
    probabilistic_edges,
    fingerprint_similarity,
    DeviceProfile,
)
from .evaluation import (
    LinkageReport,
    evaluate_event_assignments,
    evaluate_resolution,
    pair_precision_recall,
    threshold_sweep,
)
from .minhash import LSH, MinHash, minhash_jaccard, shingles
from .resolver import IdentityResolver
from .scoring import (
    FEATURE_ORDER,
    LogisticConfidenceModel,
    score_candidate_pairs,
)

__version__ = "0.1.0"

__all__ = [
    "ClickstreamConfig",
    "DeviceProfile",
    "FEATURE_ORDER",
    "IdentityResolver",
    "LinkageReport",
    "LogisticConfidenceModel",
    "LSH",
    "MinHash",
    "deterministic_edges",
    "evaluate_event_assignments",
    "evaluate_resolution",
    "fingerprint_similarity",
    "generate_clickstream",
    "minhash_jaccard",
    "pair_precision_recall",
    "probabilistic_edges",
    "score_candidate_pairs",
    "shingles",
    "threshold_sweep",
    "__version__",
]
