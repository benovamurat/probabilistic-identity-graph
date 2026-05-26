"""Confidence scoring for probabilistic identity edges.

Each candidate edge between two devices is summarized by a small
feature vector of pairwise similarities (IP overlap, user-agent
similarity, fingerprint Jaccard, timing co-occurrence, geo overlap).
A logistic model then maps the feature vector into a confidence
score in (0, 1).

Two estimation paths are supported:

1. ``LogisticConfidenceModel.fit`` runs scikit-learn's
   ``LogisticRegression`` on labelled candidate pairs (matched /
   not-matched). Use this when you have a small labelled sample
   of resolved identities to bootstrap the scorer.

2. ``LogisticConfidenceModel.from_weights`` lets you hand-set
   reasonable weights when no labelled data is available, which is
   the common bootstrap case.

The match-rate / confidence trade-off discussed in the companion
essay is consumed downstream by ``IdentityResolver``, which prunes
edges below ``min_confidence``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


FEATURE_ORDER: Sequence[str] = (
    "ip_overlap",
    "ua_similarity",
    "fingerprint_jaccard",
    "timing_cooccurrence",
    "geo_overlap",
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    out = np.empty_like(x, dtype=float)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


@dataclass
class LogisticConfidenceModel:
    """Logistic regression over similarity features.

    ``weights`` maps feature names to logistic coefficients;
    ``intercept`` is the bias term. The default constructor builds
    a hand-tuned scorer biased toward fingerprint and IP overlap,
    which mirrors the practitioner heuristic when no labelled data
    is available.
    """

    weights: Dict[str, float] = field(default_factory=dict)
    intercept: float = 0.0
    feature_names: Sequence[str] = field(default_factory=lambda: list(FEATURE_ORDER))

    @classmethod
    def from_weights(
        cls,
        weights: Optional[Dict[str, float]] = None,
        intercept: float = -2.5,
    ) -> "LogisticConfidenceModel":
        """Construct a model with explicit weights.

        The default weights produce confidences in the 0.5 to 0.85
        range for IP+UA+fingerprint matches, consistent with the
        practitioner ranges discussed in the companion essay.
        """
        default = {
            "ip_overlap": 1.6,
            "ua_similarity": 1.1,
            "fingerprint_jaccard": 3.2,
            "timing_cooccurrence": 0.9,
            "geo_overlap": 0.7,
        }
        if weights:
            default.update(weights)
        return cls(weights=default, intercept=intercept)

    def _vectorize(self, features: pd.DataFrame) -> np.ndarray:
        missing = [f for f in self.feature_names if f not in features.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")
        return features[list(self.feature_names)].to_numpy(dtype=float)

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """Confidence score for each candidate edge."""
        if not self.weights:
            raise RuntimeError("Model has no weights; call fit or from_weights first.")
        X = self._vectorize(features)
        coef = np.array([self.weights.get(f, 0.0) for f in self.feature_names])
        logits = X @ coef + self.intercept
        return _sigmoid(logits)

    def fit(
        self,
        features: pd.DataFrame,
        labels: Sequence[int],
        C: float = 1.0,
    ) -> "LogisticConfidenceModel":
        """Estimate weights from labelled candidate pairs."""
        X = self._vectorize(features)
        y = np.asarray(labels, dtype=int)
        if len(np.unique(y)) < 2:
            # All-positive or all-negative labels: keep hand-set weights.
            return self
        clf = LogisticRegression(C=C, max_iter=500, solver="liblinear")
        clf.fit(X, y)
        self.weights = {
            name: float(coef)
            for name, coef in zip(self.feature_names, clf.coef_.ravel())
        }
        self.intercept = float(clf.intercept_[0])
        return self


def score_candidate_pairs(
    features: pd.DataFrame,
    model: Optional[LogisticConfidenceModel] = None,
) -> pd.Series:
    """Score a frame of candidate pairs and return confidence."""
    if model is None:
        model = LogisticConfidenceModel.from_weights()
    return pd.Series(model.predict_proba(features), index=features.index)


__all__ = [
    "FEATURE_ORDER",
    "LogisticConfidenceModel",
    "score_candidate_pairs",
]
