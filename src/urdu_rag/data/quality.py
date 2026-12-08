"""Text quality gate for Urdu documents (roadmap stage 3).

Rejects or repairs the failures that are typical of Urdu text extracted from the web and from PDFs:
reversed text, presentation-form glyphs, non-Urdu script, garbled legacy-font output, boilerplate repetition.
Thresholds are starting points; tune them with a native-speaker audit of a few hundred samples.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field

from urdu_rag.text.normalize import normalize
from urdu_rag.text.tokenize import URDU_STOPWORDS, tokenize


@dataclass(frozen=True)
class QualityConfig:
    min_chars: int = 40
    min_arabic_letter_ratio: float = 0.8        # Arabic-script letters / all letters (after NFKC)
    max_symbol_digit_ratio: float = 0.35         # digits + symbols / non-space characters
    max_repeated_line_ratio: float = 0.3
    min_function_word_rate: float = 0.02         # only checked for texts with at least `min_tokens_for_rate` tokens
    min_tokens_for_rate: int = 20
    repair_reversed: bool = True


@dataclass
class QualityReport:
    ok: bool
    reasons: list[str]
    metrics: dict[str, float]
    text: str                                    # possibly repaired (reversal fixed); NOT normalised
    repairs: list[str] = field(default_factory=list)


def _is_presentation_form(c: str) -> bool:
    o = ord(c)
    return 0xFB50 <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF


def _is_arabic_script_letter(c: str) -> bool:
    o = ord(c)
    return c.isalpha() and (0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F)


def _function_hits(text: str) -> int:
    return sum(1 for t in tokenize(text, remove_stopwords=False) if t in URDU_STOPWORDS)


_TERMINALS = "۔؟!?."
_AUX = frozenset(normalize(w) for w in "ہے ہیں تھا تھی تھے ہوں ہو ہوا ہوئی ہوئے".split())


def _letters_reversed(line: str) -> bool:
    """Function-word counting can tell that the LETTERS inside words are reversed (it cannot tell word order: a bag of words is order-blind)."""
    base = _function_hits(line)
    flipped = _function_hits(" ".join(w[::-1] for w in line.split()))
    return flipped >= 3 and flipped >= 2 * max(base, 1)


def _order_reversed(line: str) -> bool:
    """Is the WORD ORDER reversed? Urdu is verb-final and sentences end with a terminal mark.

    Strong signal: the first word carries the terminal mark and the last word does not. Fallback (only when neither end carries a mark):
    auxiliary verbs (is, are, was...) have a mean relative position below 0.3 instead of towards the end.
    """
    words = line.split()
    if len(words) < 6:
        return False
    first_end, last_end = words[0][-1] in _TERMINALS, words[-1][-1] in _TERMINALS
    if first_end and not last_end:
        return True
    if last_end and not first_end:
        return False
    if first_end == last_end == False:                                    # noqa: E712
        pos = [i / (len(words) - 1) for i, w in enumerate(words) if normalize(w.strip(_TERMINALS + "،")) in _AUX]
        return len(pos) >= 2 and sum(pos) / len(pos) < 0.3
    return False


def repair_reversed_line(line: str) -> tuple[str, str | None]:
    """Repair PDF-style reversal. Returns (fixed_line, kind) with kind in {whole_line, letters_in_words, word_order, None}.

    whole_line = letters and word order both reversed (the usual visual-order extraction); the other two are rarer.
    Repairs are recorded in the pipeline funnel so you can audit them.
    """
    letters = _letters_reversed(line)
    fixed = " ".join(w[::-1] for w in line.split()) if letters else line
    order = _order_reversed(fixed)
    if order:
        fixed = " ".join(reversed(fixed.split()))
    if not letters and not order:
        return line, None
    return fixed, "whole_line" if letters and order else ("letters_in_words" if letters else "word_order")


def assess(text: str, cfg: QualityConfig = QualityConfig()) -> QualityReport:
    reasons: list[str] = []
    repairs: list[str] = []
    if cfg.repair_reversed:
        fixed_lines = []
        for ln in text.split("\n"):
            if len(ln.split()) >= 6:
                ln, how = repair_reversed_line(ln)
                if how:
                    repairs.append(how)
            fixed_lines.append(ln)
        text = "\n".join(fixed_lines)

    nonspace = [c for c in text if not c.isspace()]
    letters_raw = [c for c in text if c.isalpha()]
    pres = sum(_is_presentation_form(c) for c in letters_raw)
    folded = unicodedata.normalize("NFKC", text)
    letters = [c for c in folded if c.isalpha()]
    ar = sum(_is_arabic_script_letter(c) for c in letters)
    symdig = sum(1 for c in nonspace if not c.isalpha())
    toks = tokenize(folded, remove_stopwords=False)
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    rep_ratio = 1 - len(set(lines)) / len(lines) if len(lines) >= 4 else 0.0
    fw_rate = (sum(1 for t in toks if t in URDU_STOPWORDS) / len(toks)) if toks else 0.0
    metrics = {
        "chars": float(len(text.strip())),
        "tokens": float(len(toks)),
        "arabic_letter_ratio": ar / len(letters) if letters else 0.0,
        "presentation_ratio": pres / len(letters_raw) if letters_raw else 0.0,
        "symbol_digit_ratio": symdig / len(nonspace) if nonspace else 1.0,
        "repeated_line_ratio": rep_ratio,
        "function_word_rate": fw_rate,
    }
    if len(text.strip()) < cfg.min_chars:
        reasons.append("too_short")
    if metrics["arabic_letter_ratio"] < cfg.min_arabic_letter_ratio:
        reasons.append("low_arabic_script_ratio")
    if metrics["symbol_digit_ratio"] > cfg.max_symbol_digit_ratio:
        reasons.append("too_many_symbols_or_digits")
    if rep_ratio > cfg.max_repeated_line_ratio:
        reasons.append("repeated_lines")
    if len(toks) >= cfg.min_tokens_for_rate and fw_rate < cfg.min_function_word_rate:
        reasons.append("low_function_word_rate")     # typical of garbled legacy-font text: route to OCR
    if metrics["presentation_ratio"] > 0.05:
        repairs.append("presentation_forms_folded")
    return QualityReport(not reasons, reasons, metrics, text, repairs)