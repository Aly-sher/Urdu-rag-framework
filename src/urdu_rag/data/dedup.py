"""Exact and near-duplicate removal (roadmap stage 7). Pure Python + numpy, deterministic (no salted hashes)."""
from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np

from urdu_rag.text.tokenize import tokenize

_P = 4294967311            # prime just above 2**32
_MASK = 0xFFFFFFFF


def exact_key(text: str) -> str:
    return hashlib.sha1(" ".join(tokenize(text, remove_stopwords=False)).encode("utf-8")).hexdigest()


def dedup_exact(texts: Sequence[str]) -> tuple[list[int], list[int]]:
    """Return (kept_indices, dropped_indices); the first occurrence is kept."""
    seen: set[str] = set()
    kept, dropped = [], []
    for i, t in enumerate(texts):
        k = exact_key(t)
        if k in seen:
            dropped.append(i)
        else:
            seen.add(k)
            kept.append(i)
    return kept, dropped


def shingles(text: str, n: int = 5) -> np.ndarray:
    """Unique 32-bit hashes of word n-grams (a text shorter than n words becomes one shingle)."""
    toks = tokenize(text, remove_stopwords=False)
    grams = [" ".join(toks[i:i + n]) for i in range(max(1, len(toks) - n + 1))] if toks else [""]
    hs = {int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=4).digest(), "big") for g in grams}
    return np.fromiter(hs, dtype=np.uint64, count=len(hs))


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    inter = len(np.intersect1d(a, b, assume_unique=True))
    union = len(a) + len(b) - inter
    return inter / union if union else 1.0


class MinHasher:
    def __init__(self, num_perm: int = 120, seed: int = 1):
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, _P, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, _P, size=num_perm, dtype=np.uint64)
        self.num_perm = num_perm

    def signature(self, sh: np.ndarray) -> np.ndarray:
        sig = np.full(self.num_perm, np.iinfo(np.uint64).max, dtype=np.uint64)
        for start in range(0, len(sh), 2048):                       # bound memory for long documents
            chunk = sh[start:start + 2048, None] & np.uint64(_MASK)
            hashed = (chunk * self.a[None, :] + self.b[None, :]) % np.uint64(_P)
            sig = np.minimum(sig, hashed.min(axis=0))
        return sig


def near_duplicates(texts: Sequence[str], threshold: float = 0.8, num_perm: int = 120, bands: int = 20,
                    shingle_n: int = 5, seed: int = 1) -> list[int]:
    """Indices of texts that are near-duplicates (Jaccard >= threshold on word n-grams) of an EARLIER kept text.

    MinHash + banded LSH propose candidates; every candidate is verified with the exact Jaccard before a text is dropped,
    so the LSH can miss a pair but never removes a text that is not truly similar. `bands` must divide `num_perm`.

    Candidate probability for a pair with Jaccard s is 1 - (1 - s^r)^b with r = num_perm / bands. With 20 bands of 6 rows (the default),
    a pair at s = 0.8 is proposed with probability 0.998 and at s = 0.6 with about 0.6; with 10 bands of 12 rows it was only 0.51 at s = 0.8.
    More bands cost more exact verifications, not more wrong removals.
    """
    if num_perm % bands:
        raise ValueError("bands must divide num_perm")
    rows = num_perm // bands
    hasher = MinHasher(num_perm, seed)
    buckets: list[dict[bytes, list[int]]] = [{} for _ in range(bands)]
    kept_sh: dict[int, np.ndarray] = {}
    dropped: list[int] = []
    for i, t in enumerate(texts):
        sh = shingles(t, shingle_n)
        sig = hasher.signature(sh)
        keys = [sig[b * rows:(b + 1) * rows].tobytes() for b in range(bands)]
        cand = {j for b, k in enumerate(keys) for j in buckets[b].get(k, ())}
        if any(jaccard(sh, kept_sh[j]) >= threshold for j in cand):
            dropped.append(i)
            continue
        kept_sh[i] = sh
        for b, k in enumerate(keys):
            buckets[b].setdefault(k, []).append(i)
    return dropped