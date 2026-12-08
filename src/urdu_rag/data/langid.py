"""Language identification for Urdu filtering (roadmap stage 4).

`HeuristicLangID` separates Urdu from Persian, Arabic and Shahmukhi Punjabi using function-word markers. It is a cheap first filter and
has known limits (short texts, heavy code-mixing, Punjabi-Urdu blends). For production, plug in a trained model through the
`LangID` protocol, for example `FastTextLangID` with a downloaded fastText language-ID model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from urdu_rag.text.normalize import normalize
from urdu_rag.text.tokenize import tokenize

_RAW_MARKERS = {
    "urdu": "ہے ہیں تھا تھی تھے کا کی کے کو میں سے پر اور نہیں ہوا ہوئی ہوتا کیا کہ یہ وہ بھی لیے".split(),
    "persian": "است نیست برای های می کرد شد این را با از که آن".split(),
    "arabic": "في من على إلى هذا التي الذي ما لا أن كان هذه عن".split(),
    "punjabi": "دا دی دے نوں وچ اے توں کیتا آں ہاں نیں سی".split(),
}
# markers go through the same normaliser as the text, so Arabic-vs-Urdu letter variants cannot break matching
_MARKERS = {lang: frozenset(normalize(w) for w in words) for lang, words in _RAW_MARKERS.items()}
_URDU_ONLY_LETTERS = set("ٹڈڑںے")


@dataclass(frozen=True)
class LangResult:
    label: str          # urdu | persian | arabic | punjabi | unknown
    confidence: float   # marker-rate margin, not a calibrated probability


class LangID(Protocol):
    def predict(self, text: str) -> LangResult: ...


class HeuristicLangID:
    def __init__(self, min_rate: float = 0.03, margin: float = 1.5, short_tokens: int = 10):
        self.min_rate, self.margin, self.short_tokens = min_rate, margin, short_tokens

    def predict(self, text: str) -> LangResult:
        toks = tokenize(text, remove_stopwords=False)
        if not toks:
            return LangResult("unknown", 0.0)
        rates = {lang: sum(1 for t in toks if t in markers) / len(toks) for lang, markers in _MARKERS.items()}
        (top, top_rate), (_, second) = sorted(rates.items(), key=lambda kv: -kv[1])[:2]
        if len(toks) < self.short_tokens and top_rate == 0:
            # short text with no rival markers: accept as Urdu only if it contains Urdu-specific letters
            return LangResult("urdu", 0.3) if any(c in _URDU_ONLY_LETTERS for c in text) else LangResult("unknown", 0.0)
        if top_rate >= self.min_rate and top_rate >= self.margin * max(second, 1e-9):
            return LangResult(top, top_rate - second)
        return LangResult("unknown", 0.0)


class FastTextLangID:
    """Adapter for a fastText language-ID model (e.g. GlotLID). Experimental: not exercised in CI."""

    def __init__(self, model_path: str, urdu_label: str = "urd_Arab", min_conf: float = 0.7):
        import fasttext  # lazy

        self._m = fasttext.load_model(model_path)
        self.urdu_label, self.min_conf = urdu_label, min_conf

    def predict(self, text: str) -> LangResult:
        labels, probs = self._m.predict(" ".join(text.split()), k=1)
        label = labels[0].replace("__label__", "")
        conf = float(probs[0])
        if label.startswith(self.urdu_label) and conf >= self.min_conf:
            return LangResult("urdu", conf)
        return LangResult("unknown" if conf < self.min_conf else label, conf)