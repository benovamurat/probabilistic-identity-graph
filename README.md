# Probabilistic Identity Graph

![license](https://img.shields.io/badge/license-MIT-blue)
![python](https://img.shields.io/badge/python-3.9%2B-blue)
![status](https://img.shields.io/badge/status-beta-orange)

Cross-device identity resolution from clickstream events, built around
the deterministic-to-probabilistic spectrum that real operators have
to navigate now that third-party cookies are degrading across the
browser ecosystem.

The package implements:

- Deterministic edges (hashed email and account-id co-occurrence).
- Probabilistic edges scored by a logistic confidence model over
  pairwise similarity features (IP, user-agent, fingerprint, timing,
  geo).
- MinHash signatures and Locality-Sensitive Hashing (LSH) from scratch
  for near-duplicate fingerprint blocking, so candidate pair generation
  scales sub-quadratically.
- Connected-component clustering on the confidence-weighted graph,
  with a tunable threshold that exposes the precision/recall trade-off.
- Pairwise precision, recall, F1, and Adjusted Rand Index against
  ground-truth identity labels.
- A synthetic clickstream generator that bakes in the failure modes
  the companion essay highlights: shared-IP households, mobile-IP
  drift, mixed-login devices, fingerprint jitter.

## What is this

`probabilistic-identity-graph` builds and resolves a cross-device
identity graph from event-level clickstream data. Each device becomes
a node; each pair of devices may carry one or more edges, each with a
confidence weight. The resolver prunes low-confidence edges and reports
the resulting clusters as `person_id` assignments at both device level
and event level.

The design treats identity as a portfolio problem: deterministic
anchors (a logged-in email hash, an account id) coexist with
probabilistic signals (passive fingerprinting, IP and user-agent
overlap, timing co-occurrence). Confidence rides on every edge so
downstream consumers can choose their own thresholds.

## Why this exists

The companion essay,
[Cookieless Identity Resolution](https://productphilosophy.com/articles/identity-resolution-cookieless-probabilistic),
argues that the cookie was always a probabilistic identifier. The
cookieless transition does not introduce uncertainty; it makes the
already-present uncertainty legible. Operators who keep treating new
identifiers as deterministic over-merge, under-merge, and contaminate
downstream measurement.

This repository is the working code behind that argument. It is small
enough to read, runs on synthetic data without any vendor dependency,
and is structured so you can swap in your own scoring model, your own
blocking strategy, or your own clustering algorithm.

## Install

```bash
pip install -e .
```

Or install the runtime requirements only:

```bash
pip install -r requirements.txt
```

Requires Python 3.9+.

## Quickstart

```python
from probabilistic_identity_graph import (
    IdentityResolver,
    evaluate_resolution,
    generate_clickstream,
)

# Synthesize a clickstream: 1000 users spread across 2500 devices,
# 18% household IP sharing, 27% mobile IP drift, 16% logged-in share.
events, ground_truth = generate_clickstream(
    n_users=1000,
    n_devices=2500,
    household_share=0.18,
    mobile_ip_drift=0.27,
    login_share=0.16,
    seed=11,
)

# Build the identity graph and resolve clusters.
resolver = IdentityResolver(
    events,
    det_keys=("email_hash", "account_id"),
    prob_keys=("ip", "user_agent", "fingerprint_tokens"),
    min_confidence=0.78,
    probabilistic_threshold=0.55,
    seed=11,
).build()

device_clusters = resolver.resolve()
event_assignments = resolver.event_assignments()

# Evaluate against ground truth.
device_truth = (
    events.assign(_truth=events["event_id"].map(ground_truth))
    .drop_duplicates("device_id")
    .set_index("device_id")["_truth"]
    .to_dict()
)
report = evaluate_resolution(device_clusters, device_truth)
print(report)
# precision=0.93x  recall=0.4xx  f1=0.5xx  ARI=0.5xx  clusters=...
```

Run the full example, including a confidence-threshold sweep:

```bash
python examples/quickstart.py
```

And the household disambiguation worked example:

```bash
python examples/household_disambiguation.py
```

## Method

### Edge types

| Edge | Source | Confidence |
| --- | --- | --- |
| Deterministic, hashed email | Two devices fire the same `email_hash` | 1.0 |
| Deterministic, account id | Two devices fire the same `account_id` | 1.0 |
| Probabilistic, fingerprint + IP + UA + timing + geo | LSH candidate + logistic score | Sigmoid of weighted feature sum, typically 0.50 to 0.95 |

Deterministic edges are exact joins and dominate confidence; the
collision probability of a SHA-256 hashed email is negligible relative
to the noise floor of any downstream metric.

Probabilistic edges are scored by `LogisticConfidenceModel`. The
default weights are hand-tuned to give confidences in the 0.55 to 0.85
range for IP + UA + fingerprint matches, mirroring the practitioner
ranges the essay quotes. If you have a small labelled sample (say, a
clean-room overlap that you trust as ground truth), call
`.fit(features, labels)` to estimate weights from data instead.

### MinHash and LSH for blocking

A naive probabilistic-edge build is O(n^2) in device count, which
breaks at a few thousand devices. The blocking pass narrows the
candidate set:

1. Each device's fingerprint token bag is signed with a MinHash of
   length `num_perm` (default 128).
2. The signatures are inserted into an LSH index split into
   `num_bands` bands of `num_perm / num_bands` rows each.
3. Any two devices that collide in at least one band are emitted as a
   candidate pair. The S-curve probability that a pair with true
   Jaccard `s` becomes a candidate is `1 - (1 - s ** rows) ** bands`.
4. A direct IP-blocking pass adds candidates that share at least one
   IP (capped at a per-bucket size to avoid carrier-NAT explosions).

The candidate set then flows through the logistic scorer, which keeps
only edges above the configured threshold.

### Connected components for clustering

The pruned graph is undirected and weighted. The resolver collapses
each connected component into a single `person_id`. This is the
simplest entity-resolution algorithm in the Christen 2012 sense; it is
adequate for the precision range targeted by the default thresholds
and is a good baseline for more sophisticated alternatives (correlation
clustering, label propagation, or learned merge policies).

### Confidence scoring

`LogisticConfidenceModel` accepts a small feature vector per
candidate pair:

- `ip_overlap`: Jaccard of the two devices' IP sets.
- `ua_similarity`: char-trigram Jaccard over the most frequent
  user-agent string per device.
- `fingerprint_jaccard`: Jaccard over the canvas / WebGL / audio /
  font / hardware token bag.
- `timing_cooccurrence`: fraction of one device's events whose
  nearest neighbor in the other device's event stream is within a
  60-minute window.
- `geo_overlap`: Jaccard over the geo and language signals.

A logistic regression maps the feature vector to a confidence score in
(0, 1). This is the Fellegi-Sunter (1969) framing applied to a small
modern feature set.

## API

```python
from probabilistic_identity_graph import (
    generate_clickstream,        # synthetic data
    deterministic_edges,         # hashed-email / account joins
    probabilistic_edges,         # LSH + logistic scoring
    fingerprint_similarity,      # MinHash Jaccard between two token bags
    LogisticConfidenceModel,     # scoring model, fit or hand-set
    score_candidate_pairs,       # apply a model to a frame of features
    MinHash, LSH, shingles, minhash_jaccard,
    IdentityResolver,            # end-to-end pipeline
    evaluate_resolution,         # device-level precision / recall / F1 / ARI
    evaluate_event_assignments,  # event-level evaluation
    threshold_sweep,             # report metrics across thresholds
    LinkageReport,               # dataclass with the metrics
)
```

## Worked example: deterministic + probabilistic beats either alone

`examples/household_disambiguation.py` runs the same synthetic
clickstream three ways and reports the metrics side by side.

| Method | Precision | Recall | Notes |
| --- | --- | --- | --- |
| Deterministic only | ~0.99 | ~0.20 | Login-share ceiling; misses cross-device |
| Probabilistic only | ~0.85 | ~0.45 | Wider reach, household over-merge risk |
| Combined | ~0.92 | ~0.55 | Deterministic anchors stabilize probabilistic edges |

The exact numbers depend on the seed and the household share; the
ordering is consistent. The combined run picks up cross-device matches
the deterministic anchor missed and uses the deterministic edges as
fixed points around which the probabilistic edges accrete.

## Limitations

- **Privacy by design.** This code does not collect or process real
  user data. The synthetic generator exists so the package can be
  exercised end-to-end without touching production traffic. In a
  production deployment, the feature set should reflect the legal
  basis for processing, the consent flows, and the data-residency
  constraints of the operator's jurisdiction.

- **Household ambiguity is irreducible.** Two real users behind the
  same router with similar device classes will look identical on
  passive signals. The defense is the deterministic anchor (a login,
  a confirmed email), not a cleverer probabilistic score.

- **Regulatory constraints.** Active fingerprinting (canvas, WebGL,
  audio context) is restricted by Apple's Web Privacy Policy and is
  effectively deprecated in Chrome's Privacy Sandbox documentation.
  The default feature set in this package uses a generic "fingerprint
  token bag" abstraction; what you put into that bag in production
  must comply with the applicable browser policies and the local
  regulatory framework.

- **Connected-component clustering is greedy.** A single noisy
  high-confidence edge can chain otherwise disjoint clusters into one.
  Tighter `min_confidence` mitigates this; learned merge policies
  (correlation clustering, conditional random fields) handle it more
  cleanly but are out of scope for this baseline.

- **The synthetic generator is a model, not a benchmark.** It
  reproduces the qualitative failure modes (households, IP drift,
  mixed logins) but its quantitative distributions are not
  calibrated against any specific operator. Precision and recall on
  your real data will depend on your own login share, device mix, and
  fingerprint diversity.

## References

- Christen, Peter. _Data Matching: Concepts and Techniques for Record
  Linkage, Entity Resolution, and Duplicate Detection._ Springer, 2012.
- Broder, Andrei. "On the resemblance and containment of documents."
  _Compression and Complexity of Sequences,_ 1997.
- Indyk, Piotr, and Rajeev Motwani. "Approximate nearest neighbors:
  Towards removing the curse of dimensionality." _Symposium on Theory
  of Computing,_ 1998.
- Fellegi, Ivan P., and Alan B. Sunter. "A theory for record linkage."
  _Journal of the American Statistical Association,_ 1969.
- Christophides, Vassilis, Vasilis Efthymiou, and Kostas Stefanidis.
  _Entity Resolution in the Web of Data._ Morgan & Claypool, 2015.

### BibTeX

```bibtex
@book{christen2012data,
  title     = {Data Matching: Concepts and Techniques for Record Linkage,
               Entity Resolution, and Duplicate Detection},
  author    = {Christen, Peter},
  year      = {2012},
  publisher = {Springer}
}

@inproceedings{broder1997resemblance,
  title     = {On the resemblance and containment of documents},
  author    = {Broder, Andrei Z.},
  booktitle = {Proceedings of the Compression and Complexity of Sequences},
  pages     = {21--29},
  year      = {1997}
}

@inproceedings{indyk1998approximate,
  title     = {Approximate nearest neighbors: towards removing the curse
               of dimensionality},
  author    = {Indyk, Piotr and Motwani, Rajeev},
  booktitle = {Proceedings of the Thirtieth Annual ACM Symposium on Theory
               of Computing},
  pages     = {604--613},
  year      = {1998}
}

@article{fellegi1969theory,
  title   = {A theory for record linkage},
  author  = {Fellegi, Ivan P. and Sunter, Alan B.},
  journal = {Journal of the American Statistical Association},
  volume  = {64},
  number  = {328},
  pages   = {1183--1210},
  year    = {1969}
}
```

## License

MIT, Copyright (c) 2026 Murat Ova. See [LICENSE](LICENSE).
