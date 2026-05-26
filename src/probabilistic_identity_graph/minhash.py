"""From-scratch MinHash and Locality-Sensitive Hashing (LSH).

MinHash gives an unbiased estimator of the Jaccard similarity between
two sets, using fixed-length integer signatures. LSH banding then lets
you find near-duplicate signature pairs in roughly linear time, instead
of evaluating all O(n^2) candidate pairs.

References
----------
Broder (1997), On the Resemblance and Containment of Documents.
Indyk and Motwani (1998), Approximate Nearest Neighbors:
    Towards Removing the Curse of Dimensionality.

The implementation here uses universal hashing of token hashes:
for each of ``num_perm`` permutations we draw a random ``(a, b)``
pair and compute ``(a * h(token) + b) mod p``, taking the minimum
across the token set. ``p`` is a large prime, well above 2^32.

For LSH we split the signature into ``num_bands`` bands of ``rows_per_band``
rows each (with ``num_perm == num_bands * rows_per_band``), and any two
signatures that agree on at least one band are emitted as candidate
pairs. The probability that a pair with true Jaccard ``s`` becomes a
candidate is ``1 - (1 - s ** rows_per_band) ** num_bands``, which is
the classic S-curve.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np

# A Mersenne prime above 2^61, plenty of headroom for 32-bit token hashes.
_PRIME = (1 << 61) - 1
_MAX_HASH = (1 << 32) - 1


def _token_hash(token: str) -> int:
    """Deterministic 32-bit token hash.

    Uses Python's ``hash`` then folds into 32 bits. The fold loses
    a little entropy but is independent across token values, which is
    what universal hashing needs.
    """
    h = hash(token)
    return (h & _MAX_HASH) ^ ((h >> 32) & _MAX_HASH)


def shingles(text: str, k: int = 3) -> Set[str]:
    """Character k-shingles of a string.

    The string is lowercased and whitespace-normalized before shingling.
    Returns the empty set for strings shorter than ``k``.
    """
    if text is None:
        return set()
    s = " ".join(text.lower().split())
    if len(s) < k:
        return {s} if s else set()
    return {s[i : i + k] for i in range(len(s) - k + 1)}


@dataclass
class MinHash:
    """Fixed-length MinHash signature for a single set."""

    num_perm: int = 128
    seed: int = 0

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        # ``a`` must be non-zero; ``b`` can be zero.
        self.a = rng.integers(1, _PRIME, size=self.num_perm, dtype=np.int64)
        self.b = rng.integers(0, _PRIME, size=self.num_perm, dtype=np.int64)

    def signature(self, tokens: Iterable[str]) -> np.ndarray:
        """Compute the MinHash signature for a token iterable."""
        tokens = list(tokens)
        if not tokens:
            return np.full(self.num_perm, _MAX_HASH, dtype=np.int64)
        hashes = np.array(
            [_token_hash(t) for t in tokens], dtype=np.int64
        )
        # broadcast: (num_perm, n_tokens)
        permuted = (self.a[:, None] * hashes[None, :] + self.b[:, None]) % _PRIME
        permuted &= _MAX_HASH
        return permuted.min(axis=1).astype(np.int64)

    @staticmethod
    def jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
        """Unbiased Jaccard estimate from two signatures of equal length."""
        if sig_a.shape != sig_b.shape:
            raise ValueError("Signatures must have the same length.")
        if sig_a.size == 0:
            return 0.0
        return float(np.mean(sig_a == sig_b))


@dataclass
class LSH:
    """Banding-based LSH index over MinHash signatures.

    Parameters
    ----------
    num_perm : int
        Length of the signatures inserted into this index.
    num_bands : int
        Number of bands; signature is split into ``num_bands`` equal
        slices of ``num_perm // num_bands`` rows each.
    """

    num_perm: int = 128
    num_bands: int = 32

    def __post_init__(self) -> None:
        if self.num_perm % self.num_bands != 0:
            raise ValueError("num_perm must be divisible by num_bands.")
        self.rows_per_band = self.num_perm // self.num_bands
        self._buckets: List[Dict[bytes, List[str]]] = [
            defaultdict(list) for _ in range(self.num_bands)
        ]
        self._signatures: Dict[str, np.ndarray] = {}

    def insert(self, key: str, signature: np.ndarray) -> None:
        """Add a signature under the given key."""
        if signature.shape[0] != self.num_perm:
            raise ValueError(
                f"Signature length {signature.shape[0]} != num_perm {self.num_perm}."
            )
        self._signatures[key] = signature
        for band in range(self.num_bands):
            start = band * self.rows_per_band
            end = start + self.rows_per_band
            band_sig = signature[start:end].tobytes()
            self._buckets[band][band_sig].append(key)

    def query(self, signature: np.ndarray) -> Set[str]:
        """Return all keys that share at least one band with the query."""
        candidates: Set[str] = set()
        for band in range(self.num_bands):
            start = band * self.rows_per_band
            end = start + self.rows_per_band
            band_sig = signature[start:end].tobytes()
            bucket = self._buckets[band].get(band_sig)
            if bucket:
                candidates.update(bucket)
        return candidates

    def candidate_pairs(self) -> Set[Tuple[str, str]]:
        """Enumerate all candidate near-duplicate pairs."""
        pairs: Set[Tuple[str, str]] = set()
        for buckets in self._buckets:
            for keys in buckets.values():
                if len(keys) < 2:
                    continue
                for i in range(len(keys)):
                    for j in range(i + 1, len(keys)):
                        a, b = keys[i], keys[j]
                        if a < b:
                            pairs.add((a, b))
                        else:
                            pairs.add((b, a))
        return pairs


def minhash_jaccard(
    set_a: Sequence[str],
    set_b: Sequence[str],
    num_perm: int = 128,
    seed: int = 0,
) -> float:
    """Convenience function: Jaccard estimate between two token sets."""
    mh = MinHash(num_perm=num_perm, seed=seed)
    return MinHash.jaccard(mh.signature(set_a), mh.signature(set_b))


__all__ = [
    "MinHash",
    "LSH",
    "shingles",
    "minhash_jaccard",
]
