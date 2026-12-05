"""BM25 hard-negative mining with false-negative protection.

Fixes versus the original: passages (not whole articles); one shared tokeniser (punctuation and stopwords handled);
candidates are drawn from a rank window; anything containing the positive text or the known answer, anything that is
near-duplicate of the positive, and anything rejected by an optional model-based filter is excluded; queries come from the
caller instead of being hard-coded.
"""
from __future__ import annotations

import logging
from collections import Counter
from typing import Callable, Optional, Sequence

from urdu_rag.core.retrieval import BM25Retriever
from urdu_rag.text.normalize import normalize
from urdu_rag.text.tokenize import tokenize

logger = logging.getLogger(__name__)


def _jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if (sa | sb) else 0.0


class BM25HardNegativeMiner:
    def __init__(self, corpus: Sequence[str], corpus_ids: Optional[Sequence[str]] = None, remove_stopwords: bool = True):
        self.texts = list(corpus)
        self.ids = list(corpus_ids) if corpus_ids is not None else [str(i) for i in range(len(self.texts))]
        self._norm = [normalize(t) for t in self.texts]
        self.retriever = BM25Retriever(self.ids, self.texts, remove_stopwords=remove_stopwords)
        self._index = {d: i for i, d in enumerate(self.ids)}
        self.stats: Counter = Counter()

    def mine_triplets(self, queries: Sequence[str], positives: Sequence[str], k_negatives: int = 3, skip_top: int = 0,
                      pool: int = 50, answers: Optional[Sequence[Optional[str]]] = None, max_overlap: float = 0.8,
                      is_false_negative: Optional[Callable[[str, str], bool]] = None) -> list[tuple[str, str, str]]:
        """Return (query, positive, negative) triplets. `skip_top` skips the very top ranks (likely true positives)."""
        if len(queries) != len(positives):
            raise ValueError("queries and positives must have the same length")
        if answers is not None and len(answers) != len(queries):
            raise ValueError("answers must align with queries")
        triplets: list[tuple[str, str, str]] = []
        self.stats = Counter()
        for qi, (q, pos) in enumerate(zip(queries, positives)):
            pos_n, pos_toks = normalize(pos), tokenize(pos)
            ans_n = normalize(answers[qi]) if answers and answers[qi] else None
            taken = 0
            for doc_id, _ in self.retriever.search(q, skip_top + pool)[skip_top:]:
                cand = self._norm[self._index[doc_id]]
                reason = None
                if pos_n and (pos_n in cand or cand in pos_n):
                    reason = "contains_or_inside_positive"
                elif ans_n and ans_n in cand:
                    reason = "contains_answer"
                elif _jaccard(tokenize(cand), pos_toks) >= max_overlap:
                    reason = "near_duplicate_of_positive"
                elif is_false_negative is not None and is_false_negative(q, self.texts[self._index[doc_id]]):
                    reason = "rejected_by_filter"
                if reason:
                    self.stats[reason] += 1
                    continue
                triplets.append((q, pos, self.texts[self._index[doc_id]]))
                taken += 1
                if taken >= k_negatives:
                    break
            if taken < k_negatives:
                logger.warning("query %d: only %d/%d negatives found", qi, taken, k_negatives)
        return triplets