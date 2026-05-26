"""Quickstart: build the identity graph, resolve, print metrics.

Synthesizes a clickstream for 1000 users on 2500 devices, builds the
graph from deterministic + probabilistic edges, resolves identities
above a confidence threshold, and reports precision, recall, and ARI
versus ground truth.

Run from the repo root:
    python examples/quickstart.py
"""

from __future__ import annotations

import pandas as pd

from probabilistic_identity_graph import (
    IdentityResolver,
    evaluate_event_assignments,
    evaluate_resolution,
    generate_clickstream,
    threshold_sweep,
)


def main() -> None:
    events, ground_truth = generate_clickstream(
        n_users=1000,
        n_devices=2500,
        household_share=0.18,
        mobile_ip_drift=0.27,
        login_share=0.16,
        events_per_device_mean=5.4,
        seed=11,
    )
    print(f"events: {len(events):,}  devices: {events['device_id'].nunique():,}")

    device_truth = (
        events.assign(_truth=events["event_id"].map(ground_truth))
        .drop_duplicates("device_id")
        .set_index("device_id")["_truth"]
        .to_dict()
    )

    resolver = IdentityResolver(
        events,
        det_keys=("email_hash", "account_id"),
        prob_keys=("ip", "user_agent", "fingerprint_tokens"),
        min_confidence=0.78,
        probabilistic_threshold=0.55,
        num_perm=128,
        num_bands=32,
        seed=11,
    ).build()

    print(
        f"graph: {resolver.graph.number_of_nodes()} nodes, "
        f"{resolver.graph.number_of_edges()} edges"
    )
    edge_counts = resolver.edges_df["method"].value_counts().to_dict()
    print(f"edges by method: {edge_counts}")

    resolver.resolve()
    event_pred = resolver.event_assignments()

    print("\nDevice-level evaluation:")
    device_report = evaluate_resolution(resolver.clusters_, device_truth)
    print(device_report)

    print("\nEvent-level evaluation:")
    event_report = evaluate_event_assignments(event_pred, ground_truth)
    print(event_report)

    print("\nConfidence-threshold sweep (device-level):")
    sweep = threshold_sweep(
        resolver.edges_df,
        devices=list(resolver.graph.nodes()),
        device_truth=device_truth,
        thresholds=(0.55, 0.65, 0.72, 0.78, 0.85, 0.92),
    )
    pd.set_option("display.float_format", "{:.3f}".format)
    print(
        sweep[
            ["threshold", "precision", "recall", "f1", "n_predicted_clusters"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
