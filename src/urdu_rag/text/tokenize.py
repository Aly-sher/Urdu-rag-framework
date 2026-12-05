"""Lexical tokenisation shared by BM25, hard-negative mining, decontamination and groundedness checks.

Using ONE tokeniser everywhere matters: the original code split on single spaces, which left
punctuation attached (the Urdu question mark made 'ہے؟' differ from 'ہے').
"""
from __future__ import annotations

import unicodedata

from urdu_rag.text.normalize import DEFAULT_CONFIG, NormalizeConfig, normalize

# Seed list of very common function words. Negation (نہیں) is deliberately NOT a stopword.
# Validate/extend with a native speaker before publishing results.
_STOPWORDS_RAW = """
ہے ہیں تھا تھی تھے ہو ہوا ہوئی ہوئے ہوتا ہوتی ہوتے کا کی کے کو میں سے پر نے اور یا کہ جو یہ وہ بھی تو
ایک کیا کون کس کہاں کب کیسے کیوں اس ان ہم آپ لیے لئے ساتھ بعد پہلے تک کر کرنا گیا گئی گئے سا سی
"""
URDU_STOPWORDS = frozenset(normalize(w) for w in _STOPWORDS_RAW.split())


def tokenize(text: str, remove_stopwords: bool = True, cfg: NormalizeConfig = DEFAULT_CONFIG) -> list[str]:
    """Normalise, turn punctuation/symbols/separators into spaces, lowercase Latin, split on whitespace."""
    t = normalize(text, cfg).lower()
    t = "".join(" " if unicodedata.category(c)[0] in "PSZC" else c for c in t)
    toks = t.split()
    if remove_stopwords:
        toks = [w for w in toks if w not in URDU_STOPWORDS]
    return toks