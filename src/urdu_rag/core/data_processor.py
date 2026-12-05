"""Corpus quality filtering and train/eval decontamination (normalisation-aware)."""
from __future__ import annotations

import logging
from typing import Iterable

from urdu_rag.text.tokenize import tokenize

logger = logging.getLogger(__name__)


def _is_arabic_script_letter(c: str) -> bool:
    o = ord(c)
    return c.isalpha() and (0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0xFB50 <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF)


class UrduDataProcessor:
    def filter_by_urdu_heuristic(self, texts: list[str], threshold: float = 0.6) -> list[str]:
        """Keep texts where Arabic-script letters make up >= threshold of ALL letters.

        The denominator is letters only. The original divided by all non-space characters, so digits and
        punctuation counted against Urdu text and legitimate articles were dropped.
        """
        kept = []
        for t in texts:
            letters = [c for c in t if c.isalpha()]
            if not letters:
                continue
            if sum(_is_arabic_script_letter(c) for c in letters) / len(letters) >= threshold:
                kept.append(t)
        logger.info("Urdu-script filter kept %d/%d texts", len(kept), len(texts))
        return kept

    @staticmethod
    def _ngrams(tokens: list[str], n: int, min_tokens: int) -> Iterable[tuple[str, ...]]:
        if len(tokens) >= n:
            for i in range(len(tokens) - n + 1):
                yield tuple(tokens[i:i + n])
        elif len(tokens) >= min_tokens:
            yield tuple(tokens)          # short eval text: match it as one whole sequence

    def decontaminate_with_report(self, train_texts: list[str], eval_texts: list[str], ngram_size: int = 8,
                                  min_tokens: int = 4) -> tuple[list[str], list[int]]:
        """Drop training texts sharing any n-gram with an eval text. Returns (clean_texts, removed_indices).

        Both sides go through the same Urdu normaliser and tokeniser first (stopwords kept), so Arabic-vs-Urdu
        letter variants, diacritics and punctuation cannot hide an overlap. Eval texts shorter than `ngram_size`
        tokens are matched as whole sequences (if at least `min_tokens` long); shorter ones cannot be checked and are
        counted in the log.
        """
        eval_grams: set[tuple[str, ...]] = set()
        skipped = 0
        for t in eval_texts:
            toks = tokenize(t, remove_stopwords=False)
            grams = list(self._ngrams(toks, ngram_size, min_tokens))
            if not grams:
                skipped += 1
            eval_grams.update(grams)
        if skipped:
            logger.warning("%d eval texts were too short to decontaminate against", skipped)
        short = {g for g in eval_grams if len(g) < ngram_size}
        short_lengths = {len(g) for g in short}
        clean, removed = [], []
        for i, t in enumerate(train_texts):
            toks = tokenize(t, remove_stopwords=False)
            hit = any(g in eval_grams for g in self._ngrams(toks, ngram_size, min_tokens)) if len(toks) >= min_tokens else False
            if not hit:
                # whole-sequence eval grams (shorter than n) can also appear inside a longer train text
                for m in short_lengths:
                    if any(tuple(toks[j:j + m]) in short for j in range(len(toks) - m + 1)):
                        hit = True
                        break
            if hit:
                removed.append(i)
            else:
                clean.append(t)
        logger.info("Decontamination removed %d/%d texts", len(removed), len(train_texts))
        return clean, removed

    def decontaminate(self, train_texts: list[str], eval_texts: list[str], ngram_size: int = 8) -> list[str]:
        return self.decontaminate_with_report(train_texts, eval_texts, ngram_size)[0]


def check_query_overlap(train_queries: Iterable[str], eval_queries: Iterable[str]) -> list[str]:
    """Normalised queries present in both sets (train/eval leakage guard)."""
    tr = {" ".join(tokenize(q, remove_stopwords=False)) for q in train_queries}
    return sorted({q for q in eval_queries if " ".join(tokenize(q, remove_stopwords=False)) in tr})