"""Worked example: shared-household devices.

Households (multiple users behind the same router IP) are the canonical
over-merging trap. This example forces a high household share and shows
how the confidence threshold trades off household over-merge against
genuine cross-device recall.

Run from the repo root:
    python examples/household_disambiguation.py
"""

from __future__ import annotations

import pandas as pd

from probabilistic_identity_graph import (
    IdentityResolver,
    deterministic_edges,
    evaluate_resolution,
    generate_clickstream,
    probabilistic_edges,
    threshold_sweep,
)


def main() -> None:
    events, ground_truth = generate_clickstream(
        n_users=600,
        n_devices=1500,
        household_share=0.45,  # heavy shared-IP load
        mobile_ip_drift=0.15,
        login_share=0.22,
        events_per_device_mean=4.8,
        seed=23,
    )
    print(f"events: {len(events):,}  devices: {events['device_id'].nunique():,}")

    device_truth = (
        events.drop_duplicates("device_id")
        .assign(_truth=lambda d: d["event_id"].map(ground_truth))
        .set_index("device_id")["_truth"]
        .to_dict()
    )

    # Edge-mode-only baselines: deterministic alone, probabilistic alone, both.
    det = deterministic_edges(events)
    prob = probabilistic_edges(events, threshold=0.55, seed=23)
    print(f"deterministic edges: {len(det):,}  probabilistic edges: {len(prob):,}")

    def cluster_from_edges(edges: pd.DataFrame, devices, threshold: float):
        import networkx as nx
        g = nx.Graph()
        g.add_nodes_from(devices)
        for _, row in edges.iterrows():
            if float(row["confidence"]) >= threshold:
                g.add_edge(str(row["device_a"]), str(row["device_b"]))
        return {
            node: f"p{idx:06d}"
            for idx, component in enumerate(nx.connected_components(g))
            for node in component
        }

    devices = sorted(events["device_id"].astype(str).unique())

    det_clusters = cluster_from_edges(det, devices, threshold=0.95)
    prob_clusters = cluster_from_edges(prob, devices, threshold=0.78)

    print("\nDeterministic-only:")
    print(evaluate_resolution(det_clusters, device_truth))
    print("Probabilistic-only:")
    print(evaluate_resolution(prob_clusters, device_truth))

    resolver = IdentityResolver(
        events,
        min_confidence=0.82,
        probabilistic_threshold=0.6,
        seed=23,
    ).build()
    resolver.resolve()
    print("Combined (deterministic + probabilistic):")
    print(evaluate_resolution(resolver.clusters_, device_truth))

    print("\nThreshold sweep on combined edges:")
    sweep = threshold_sweep(
        resolver.edges_df,
        devices=list(resolver.graph.nodes()),
        device_truth=device_truth,
        thresholds=(0.6, 0.7, 0.78, 0.85, 0.92, 0.98),
    )
    pd.set_option("display.float_format", "{:.3f}".format)
    print(
        sweep[
            ["threshold", "precision", "recall", "f1", "n_predicted_clusters"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
