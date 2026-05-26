"""IdentityResolver: build the graph and assign cluster ids.

The resolver is a thin pipeline:
    1. Build deterministic edges (hashed email / account id co-occurrence).
    2. Build probabilistic edges (LSH blocking + logistic confidence).
    3. Combine into a weighted, undirected ``networkx`` graph.
    4. Drop edges below ``min_confidence``.
    5. Take connected components as the resolved identity clusters.

The output is consumed by the evaluation module (precision/recall vs
ground truth) and by activation-style code that wants a stable
``person_id`` per device.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import networkx as nx
import pandas as pd

from .edges import deterministic_edges, probabilistic_edges
from .scoring import LogisticConfidenceModel


@dataclass
class IdentityResolver:
    """Resolve devices to persons via a confidence-weighted graph.

    Parameters
    ----------
    events : DataFrame
        Clickstream events; same schema as ``generate_clickstream``.
    det_keys : sequence of str
        Deterministic anchor columns to use; currently only
        ``email_hash`` and ``account_id`` are honored.
    prob_keys : sequence of str
        Passive signal columns considered by the probabilistic edge
        builder; this is informational metadata (the feature set is
        defined in ``scoring.FEATURE_ORDER``).
    min_confidence : float
        Edges with confidence below this value are dropped before
        connected-component extraction.
    """

    events: pd.DataFrame
    det_keys: Sequence[str] = field(
        default_factory=lambda: ("email_hash", "account_id")
    )
    prob_keys: Sequence[str] = field(
        default_factory=lambda: ("ip", "user_agent", "fingerprint_tokens")
    )
    min_confidence: float = 0.75
    probabilistic_threshold: float = 0.6
    model: Optional[LogisticConfidenceModel] = None
    num_perm: int = 128
    num_bands: int = 32
    seed: int = 0

    graph: nx.Graph = field(init=False, default_factory=nx.Graph)
    edges_df: pd.DataFrame = field(init=False, default_factory=pd.DataFrame)
    clusters_: Dict[str, str] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        required = {
            "device_id",
            "ip",
            "user_agent",
            "fingerprint_tokens",
            "email_hash",
            "account_id",
            "timestamp",
            "language",
            "geo_region",
        }
        missing = required - set(self.events.columns)
        if missing:
            raise ValueError(f"events frame missing columns: {sorted(missing)}")

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------
    def build(self) -> "IdentityResolver":
        """Build the edge frame and the networkx graph."""
        det = deterministic_edges(self.events)
        prob = probabilistic_edges(
            self.events,
            threshold=self.probabilistic_threshold,
            model=self.model,
            num_perm=self.num_perm,
            num_bands=self.num_bands,
            seed=self.seed,
        )
        if not prob.empty and "device_a" in prob.columns:
            prob_min = prob[["device_a", "device_b", "confidence", "method"]]
        else:
            prob_min = pd.DataFrame(
                columns=["device_a", "device_b", "confidence", "method"]
            )

        if not det.empty:
            det_min = det[["device_a", "device_b", "confidence", "method"]]
        else:
            det_min = pd.DataFrame(
                columns=["device_a", "device_b", "confidence", "method"]
            )

        combined = pd.concat([det_min, prob_min], ignore_index=True)
        if not combined.empty:
            combined = (
                combined.sort_values("confidence", ascending=False)
                .drop_duplicates(subset=["device_a", "device_b"], keep="first")
                .reset_index(drop=True)
            )
        self.edges_df = combined

        graph = nx.Graph()
        for device_id in self.events["device_id"].astype(str).unique():
            graph.add_node(device_id)
        for _, row in combined.iterrows():
            graph.add_edge(
                str(row["device_a"]),
                str(row["device_b"]),
                weight=float(row["confidence"]),
                method=str(row["method"]),
            )
        self.graph = graph
        return self

    # ------------------------------------------------------------------
    # Cluster extraction
    # ------------------------------------------------------------------
    def resolve(self, min_confidence: Optional[float] = None) -> Dict[str, str]:
        """Return ``device_id -> person_id`` after pruning low-confidence
        edges and taking connected components.

        Pass ``min_confidence`` to override the resolver default for a
        single call; the persistent setting is unchanged.
        """
        if self.graph.number_of_nodes() == 0:
            self.build()
        threshold = (
            min_confidence if min_confidence is not None else self.min_confidence
        )
        pruned = nx.Graph()
        pruned.add_nodes_from(self.graph.nodes(data=True))
        for u, v, data in self.graph.edges(data=True):
            if data.get("weight", 0.0) >= threshold:
                pruned.add_edge(u, v, **data)

        clusters: Dict[str, str] = {}
        for cluster_idx, component in enumerate(nx.connected_components(pruned)):
            person_id = f"p{cluster_idx:06d}"
            for node in component:
                clusters[node] = person_id
        self.clusters_ = clusters
        return clusters

    # ------------------------------------------------------------------
    # Activation helpers
    # ------------------------------------------------------------------
    def event_assignments(
        self, min_confidence: Optional[float] = None
    ) -> pd.Series:
        """Return per-event resolved person ids, indexed by ``event_id``."""
        clusters = self.resolve(min_confidence=min_confidence)
        return self.events.set_index("event_id")["device_id"].map(clusters)

    def device_table(self) -> pd.DataFrame:
        """Return a flat per-device table with cluster id and edge degree."""
        if not self.clusters_:
            self.resolve()
        rows = []
        for node in self.graph.nodes():
            rows.append(
                {
                    "device_id": node,
                    "person_id": self.clusters_.get(node, None),
                    "degree": self.graph.degree(node),
                }
            )
        return pd.DataFrame(rows).sort_values("device_id").reset_index(drop=True)


__all__ = ["IdentityResolver"]
