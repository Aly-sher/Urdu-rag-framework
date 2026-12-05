"""Retrievers: BM25 (native, normalisation-aware), dense (pluggable encoder, cached), and rank fusion."""
from __future__ import annotations

import hashlib
import logging
import math
from collections import Counter
from pathlib import Path
from typing import Callable, Protocol, Sequence

import numpy as np

from urdu_rag.text.normalize import normalize
from urdu_rag.text.tokenize import tokenize

logger = logging.getLogger(__name__)


class Retriever(Protocol):
    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]: ...


class BM25Retriever:
    """Okapi BM25 over normalised, punctuation-stripped tokens (the same tokeniser as everywhere else).

    Native implementation with the Lucene-style IDF, ln(1 + (N - n + 0.5) / (n + 0.5)), which is never negative. The `rank_bm25`
    package can return negative scores on small corpora because its IDF goes negative for terms present in over half the documents.
    """

    def __init__(self, doc_ids: Sequence[str], texts: Sequence[str], remove_stopwords: bool = True, k1: float = 1.5, b: float = 0.75):
        if len(doc_ids) != len(texts):
            raise ValueError("doc_ids and texts differ in length")
        self.doc_ids = list(doc_ids)
        self.remove_stopwords, self.k1, self.b = remove_stopwords, k1, b
        docs = [tokenize(t, remove_stopwords) for t in texts]
        self._len = np.array([len(d) for d in docs], dtype=np.float64)
        self._avgdl = float(self._len.mean()) if len(docs) and self._len.mean() > 0 else 1.0
        self._postings: dict[str, list[tuple[int, int]]] = {}
        for i, d in enumerate(docs):
            for term, tf in Counter(d).items():
                self._postings.setdefault(term, []).append((i, tf))
        n = len(docs)
        self._idf = {t: math.log(1.0 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self._postings.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.doc_ids))
        for term in set(tokenize(query, self.remove_stopwords)):
            for i, tf in self._postings.get(term, ()):
                norm = self.k1 * (1.0 - self.b + self.b * self._len[i] / self._avgdl)
                s[i] += self._idf[term] * tf * (self.k1 + 1.0) / (tf + norm)
        return s

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        s = self.scores(query)
        order = np.argsort(-s, kind="stable")[:k]
        return [(self.doc_ids[i], float(s[i])) for i in order]


class DenseRetriever:
    """Cosine-similarity retrieval over any encoder: encode_fn(list[str]) -> array (n, d).

    Pass `encode_fn` for tests or custom encoders; use `from_sentence_transformer` for real models.
    Embeddings are cached on disk, keyed by model name and a hash of the (normalised) texts.
    """

    def __init__(self, doc_ids: Sequence[str], texts: Sequence[str], encode_fn: Callable[[list[str]], np.ndarray],
                 model_name: str = "custom", cache_dir: Path | str | None = None, normalize_text: bool = True):
        self.doc_ids = list(doc_ids)
        self._enc = encode_fn
        self._norm = normalize if normalize_text else (lambda x: x)
        prepared = [self._norm(t) for t in texts]
        self._emb = self._load_or_encode(prepared, model_name, cache_dir)

    @staticmethod
    def _unit(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)

    def _load_or_encode(self, prepared: list[str], model_name: str, cache_dir) -> np.ndarray:
        if cache_dir is None:
            return self._unit(self._enc(prepared))
        key = hashlib.sha256((model_name + "\x00" + "\x00".join(prepared)).encode("utf-8")).hexdigest()[:24]
        path = Path(cache_dir) / f"emb_{key}.npy"
        if path.exists():
            logger.info("Loaded cached embeddings %s", path)
            return np.load(path)
        emb = self._unit(self._enc(prepared))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, emb)
        return emb

    @classmethod
    def from_sentence_transformer(cls, doc_ids, texts, model_name: str, cache_dir=None, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer  # lazy: needs `urdu-rag[ml]`

        model = SentenceTransformer(model_name)
        enc = lambda xs: model.encode(xs, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False)  # noqa: E731
        retr = cls(doc_ids, texts, enc, model_name=model_name, cache_dir=cache_dir)
        retr._model = model
        return retr

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        q = self._unit(self._enc([self._norm(query)]))[0]
        s = self._emb @ q
        order = np.argsort(-s, kind="stable")[:k]
        return [(self.doc_ids[i], float(s[i])) for i in order]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60,
                           weights: Sequence[float] | None = None) -> list[tuple[str, float]]:
    """Fuse ranked lists of doc ids: score(d) = sum_i w_i / (k + rank_i(d)), rank starting at 1."""
    weights = list(weights) if weights is not None else [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights must match rankings")
    scores: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    for w, ranking in zip(weights, rankings):
        for r, d in enumerate(ranking, start=1):
            scores[d] = scores.get(d, 0.0) + w / (k + r)
            first_seen.setdefault(d, len(first_seen))
    return sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))


class HybridRetriever:
    """BM25 + dense, fused with reciprocal rank fusion."""

    def __init__(self, lexical: Retriever, dense: Retriever, pool: int = 100, rrf_k: int = 60,
                 weights: Sequence[float] = (1.0, 1.0)):
        self.lexical, self.dense, self.pool, self.rrf_k, self.weights = lexical, dense, pool, rrf_k, weights

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        lex = [d for d, _ in self.lexical.search(query, self.pool)]
        den = [d for d, _ in self.dense.search(query, self.pool)]
        return reciprocal_rank_fusion([lex, den], self.rrf_k, self.weights)[:k]


def build_retriever(method: str, doc_ids, texts, model_name: str = "BAAI/bge-m3", cache_dir=None) -> Retriever:
    if method == "bm25":
        return BM25Retriever(doc_ids, texts)
    if method == "dense":
        return DenseRetriever.from_sentence_transformer(doc_ids, texts, model_name, cache_dir)
    if method == "hybrid":
        return HybridRetriever(BM25Retriever(doc_ids, texts),
                               DenseRetriever.from_sentence_transformer(doc_ids, texts, model_name, cache_dir))
    raise ValueError(f"unknown method '{method}' (use bm25, dense or hybrid)")