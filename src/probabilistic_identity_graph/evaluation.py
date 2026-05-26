"""Evaluation metrics for identity-resolution clusters.

The standard linkage metrics (Christen 2012) are computed over the
pairs of records that should-or-should-not be merged.

    precision = (correctly merged pairs) / (all merged pairs)
    recall    = (correctly merged pairs) / (all pairs that should be merged)
    f1        = harmonic mean

The Adjusted Rand Index (ARI) is a cluster-level companion metric
that is robust to the number of clusters and is reported alongside
pairwise precision/recall.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score


@dataclass
class LinkageReport:
    precision: float
    recall: float
    f1: float
    adjusted_rand_index: float
    true_positive_pairs: int
    false_positive_pairs: int
    false_negative_pairs: int
    n_predicted_clusters: int
    n_true_clusters: int

    def as_dict(self) -> Dict[str, float]:
        return {
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "adjusted_rand_index": self.adjusted_rand_index,
            "true_positive_pairs": self.true_positive_pairs,
            "false_positive_pairs": self.false_positive_pairs,
            "false_negative_pairs": self.false_negative_pairs,
            "n_predicted_clusters": self.n_predicted_clusters,
            "n_true_clusters": self.n_true_clusters,
        }

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"precision={self.precision:.3f}  recall={self.recall:.3f}  "
            f"f1={self.f1:.3f}  ARI={self.adjusted_rand_index:.3f}  "
            f"clusters={self.n_predicted_clusters}/{self.n_true_clusters}"
        )


def _pair_counts(labels: Mapping[str, str]) -> int:
    """Number of unordered same-label pairs in ``labels``."""
    counts: Dict[str, int] = defaultdict(int)
    for v in labels.values():
        counts[v] += 1
    total = 0
    for c in counts.values():
        total += c * (c - 1) // 2
    return total


def _within_label_pairs(labels: Mapping[str, str]) -> Iterable[tuple]:
    """Yield unordered pairs of keys that share a label."""
    groups: Dict[str, list] = defaultdict(list)
    for key, value in labels.items():
        groups[value].append(key)
    for items in groups.values():
        if len(items) < 2:
            continue
        items_sorted = sorted(items)
        for i in range(len(items_sorted)):
            for j in range(i + 1, len(items_sorted)):
                yield items_sorted[i], items_sorted[j]


def pair_precision_recall(
    predicted: Mapping[str, str],
    truth: Mapping[str, str],
) -> Dict[str, float]:
    """Pairwise precision / recall / F1.

    Both inputs map an entity key (device id, event id) to a cluster
    label. Keys present in only one map are ignored.
    """
    shared = set(predicted) & set(truth)
    if not shared:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    pred = {k: predicted[k] for k in shared}
    true = {k: truth[k] for k in shared}

    pred_pairs = set(_within_label_pairs(pred))
    true_pairs = set(_within_label_pairs(true))

    tp = len(pred_pairs & true_pairs)
    fp = len(pred_pairs - true_pairs)
    fn = len(true_pairs - pred_pairs)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positive_pairs": tp,
        "false_positive_pairs": fp,
        "false_negative_pairs": fn,
    }


def evaluate_resolution(
    predicted: Mapping[str, str],
    truth: Mapping[str, str],
) -> LinkageReport:
    """Full evaluation report: pair metrics plus ARI and cluster counts."""
    shared = sorted(set(predicted) & set(truth))
    if not shared:
        return LinkageReport(
            precision=0.0,
            recall=0.0,
            f1=0.0,
            adjusted_rand_index=0.0,
            true_positive_pairs=0,
            false_positive_pairs=0,
            false_negative_pairs=0,
            n_predicted_clusters=0,
            n_true_clusters=0,
        )

    pred_labels = [predicted[k] for k in shared]
    true_labels = [truth[k] for k in shared]
    metrics = pair_precision_recall(predicted, truth)
    ari = adjusted_rand_score(true_labels, pred_labels)
    return LinkageReport(
        precision=metrics["precision"],
        recall=metrics["recall"],
        f1=metrics["f1"],
        adjusted_rand_index=float(ari),
        true_positive_pairs=int(metrics["true_positive_pairs"]),
        false_positive_pairs=int(metrics["false_positive_pairs"]),
        false_negative_pairs=int(metrics["false_negative_pairs"]),
        n_predicted_clusters=len(set(pred_labels)),
        n_true_clusters=len(set(true_labels)),
    )


def evaluate_event_assignments(
    event_assignments: pd.Series,
    ground_truth: pd.Series,
) -> LinkageReport:
    """Evaluate assignments at the event level."""
    df = pd.concat(
        [event_assignments.rename("pred"), ground_truth.rename("truth")],
        axis=1,
    ).dropna()
    return evaluate_resolution(df["pred"].to_dict(), df["truth"].to_dict())


def threshold_sweep(
    edges: pd.DataFrame,
    devices: Sequence[str],
    device_truth: Mapping[str, str],
    thresholds: Sequence[float] = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95),
) -> pd.DataFrame:
    """Sweep confidence thresholds and report metrics at each.

    A small helper for the precision/recall trade-off discussed in
    the companion essay.
    """
    import networkx as nx  # local import to keep top-level imports light

    rows = []
    for threshold in thresholds:
        graph = nx.Graph()
        graph.add_nodes_from(devices)
        if not edges.empty:
            for _, row in edges.iterrows():
                if float(row["confidence"]) >= threshold:
                    graph.add_edge(str(row["device_a"]), str(row["device_b"]))
        predicted: Dict[str, str] = {}
        for cluster_idx, component in enumerate(nx.connected_components(graph)):
            label = f"p{cluster_idx:06d}"
            for node in component:
                predicted[node] = label
        report = evaluate_resolution(predicted, device_truth)
        rows.append(
            {
                "threshold": threshold,
                **report.as_dict(),
            }
        )
    return pd.DataFrame(rows)


__all__ = [
    "LinkageReport",
    "pair_precision_recall",
    "evaluate_resolution",
    "evaluate_event_assignments",
    "threshold_sweep",
]
