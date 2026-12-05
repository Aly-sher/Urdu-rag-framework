"""Ranking metrics over a FULL ranking of a corpus, with bootstrap confidence intervals and a paired test.

Fixes versus the original: nDCG ideal DCG uses all judged documents for the query; the baseline
no longer reports a pairwise accuracy as 'MRR'; the CLI evaluates real runs instead of hard-coded dictionaries.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from urdu_rag.text.tokenize import tokenize

Run = Mapping[str, Sequence[str]]                 # qid -> ranked doc ids (best first)
Qrels = Mapping[str, Mapping[str, float]]         # qid -> {doc_id: graded relevance}


def recall_at_k(ranked: Sequence[str], relevant: Mapping[str, float], k: int) -> float:
    rel = {d for d, g in relevant.items() if g > 0}
    return len(rel & set(ranked[:k])) / len(rel) if rel else 0.0


def reciprocal_rank(ranked: Sequence[str], relevant: Mapping[str, float], cutoff: int | None = None) -> float:
    rel = {d for d, g in relevant.items() if g > 0}
    for i, d in enumerate(ranked[:cutoff] if cutoff else ranked, start=1):
        if d in rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: Mapping[str, float], k: int) -> float:
    gains = [(2.0 ** relevant.get(d, 0.0) - 1.0) for d in ranked[:k]]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(((2.0 ** g - 1.0) for g in relevant.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


@dataclass
class RunResult:
    per_query: dict[str, dict[str, float]]
    mean: dict[str, float]
    n_evaluated: int
    n_skipped: int           # queries with no relevant docs (unanswerable) or missing from qrels

    def values(self, metric: str, qids: Sequence[str] | None = None) -> np.ndarray:
        qids = list(qids) if qids is not None else sorted(self.per_query)
        return np.array([self.per_query[q][metric] for q in qids])


def evaluate_run(run: Run, qrels: Qrels, ks: Sequence[int] = (1, 3, 5, 10), mrr_cutoff: int = 10) -> RunResult:
    per_query: dict[str, dict[str, float]] = {}
    skipped = 0
    for qid, relevant in qrels.items():
        if not any(g > 0 for g in relevant.values()):
            skipped += 1
            continue
        ranked = list(run.get(qid, []))          # a query missing from the run scores zero, not skipped
        m = {f"Recall@{k}": recall_at_k(ranked, relevant, k) for k in ks}
        m[f"MRR@{mrr_cutoff}"] = reciprocal_rank(ranked, relevant, mrr_cutoff)
        m["nDCG@10"] = ndcg_at_k(ranked, relevant, 10)
        per_query[qid] = m
    metrics = sorted({k for m in per_query.values() for k in m})
    mean = {k: float(np.mean([m[k] for m in per_query.values()])) for k in metrics} if per_query else {}
    return RunResult(per_query, mean, len(per_query), skipped)


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = 10000, seed: int = 0) -> dict[str, float]:
    """Compare system A and B on the SAME queries. Returns mean difference (A-B), 95% CI and a two-sided p-value."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or len(a) == 0:
        raise ValueError("paired samples must be non-empty and the same length")
    d = a - b
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"mean_diff": float(d.mean()), "ci_low": float(np.quantile(boots, 0.025)),
            "ci_high": float(np.quantile(boots, 0.975)), "p_value": float(min(p, 1.0))}


def format_report(result: RunResult, n_boot: int = 2000) -> str:
    lines = [f"queries evaluated: {result.n_evaluated} (skipped, no relevant docs: {result.n_skipped})",
             f"{'metric':<10} {'mean':>7}   95% bootstrap CI"]
    for m, mean in result.mean.items():
        lo, hi = bootstrap_ci(result.values(m), n_boot)
        lines.append(f"{m:<10} {mean:7.3f}   [{lo:.3f}, {hi:.3f}]")
    if result.n_evaluated < 30:
        lines.append("WARNING: fewer than 30 queries. Intervals are very wide; treat as a smoke test, not evidence.")
    return "\n".join(lines)


class RetrievalEvaluator:
    """Backwards-compatible wrapper around the functions above."""

    def __init__(self, k_values: Sequence[int] | None = None):
        self.k_values = list(k_values) if k_values else [1, 3, 5, 10]

    def compute_recall_at_k(self, retrieved_ids, relevant_ids, k):
        return recall_at_k(list(retrieved_ids), {d: 1.0 for d in relevant_ids}, k)

    def compute_mrr(self, retrieved_ids, relevant_ids):
        return reciprocal_rank(list(retrieved_ids), {d: 1.0 for d in relevant_ids})

    def compute_ndcg_at_k(self, retrieved_ids, relevances, k):
        return ndcg_at_k(list(retrieved_ids), relevances, k)

    def evaluate(self, predictions, ground_truth, relevances=None):
        qrels = {q: (dict(relevances[q]) if relevances and q in relevances else {d: 1.0 for d in docs})
                 for q, docs in ground_truth.items()}
        res = evaluate_run(predictions, qrels, self.k_values, mrr_cutoff=max(self.k_values))
        out = {k: v for k, v in res.mean.items() if k.startswith("Recall@")}
        out["MRR"] = float(np.mean([reciprocal_rank(list(predictions.get(q, [])),
                                                    {d: 1.0 for d in ground_truth[q]}) for q in res.per_query])) if res.per_query else 0.0
        out["nDCG@10"] = res.mean.get("nDCG@10", 0.0)
        return out


# ---------------------------------------------------------------- groundedness proxy

@dataclass(frozen=True)
class GroundednessReport:
    score: float                    # share of answer content tokens found in the context
    unsupported: tuple[str, ...]    # content tokens NOT found in the context (inspect these!)
    fully_supported: bool           # True only if every content token is in the context


class LexicalGroundednessProxy:
    """Lexical-overlap proxy for groundedness. NOT an entailment or faithfulness measure.

    Known limits (tested): a verbatim copy of the context scores 1.0; paraphrases with different words are penalised;
    and it cannot tell that a swapped entity is wrong beyond listing it as unsupported. Use `unsupported` /
    `fully_supported` (strict) rather than the graded score for hallucination flagging, and validate against an NLI model
    and human labels before reporting results.
    """

    def analyze(self, answer: str, context: str) -> GroundednessReport:
        ctx = set(tokenize(context, remove_stopwords=True))
        ans = tokenize(answer, remove_stopwords=True)
        if not ans:
            return GroundednessReport(0.0, (), False)
        unsupported = tuple(dict.fromkeys(t for t in ans if t not in ctx))
        supported = sum(1 for t in ans if t in ctx)
        return GroundednessReport(supported / len(ans), unsupported, not unsupported)

    def compute_faithfulness(self, answer: str, context: str) -> float:      # kept for backwards compatibility
        return self.analyze(answer, context).score


FaithfulnessEvaluator = LexicalGroundednessProxy      # deprecated alias