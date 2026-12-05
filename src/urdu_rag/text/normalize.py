"""Urdu text normalisation for retrieval. Every step is a documented, switchable option.

Order matters: NFKC/NFC first (folds Arabic presentation forms and composes letters such as
waw + hamza), and only then strip diacritics, so composed letters are never broken.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

ARABIC_INDIC = {ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")}
PERSIAN_INDIC = {ord(c): str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")}
LETTER_MAP = {
    0x064A: "\u06CC",   # Arabic yeh -> Urdu/Farsi yeh
    0x0649: "\u06CC",   # alef maksura -> yeh
    0x0643: "\u06A9",   # Arabic kaf -> keheh
    0x0647: "\u06C1",   # Arabic heh -> heh goal (U+06BE, the aspiration heh, is left alone)
}
_BIDI = re.compile("[\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_DIACRITICS = re.compile("[\u064b-\u0653\u0656-\u065f\u0670]")   # keeps hamza marks 0654/0655
_WS = re.compile(r"\s+")


@dataclass(frozen=True)
class NormalizeConfig:
    nfkc: bool = True                  # folds Arabic presentation forms (common in PDF extraction)
    letter_variants: bool = True
    strip_diacritics: bool = True
    strip_tatweel: bool = True
    digits_to_ascii: bool = True
    zwnj: str = "remove"               # 'remove' | 'space' | 'keep'
    strip_zwj: bool = True


DEFAULT_CONFIG = NormalizeConfig()


def normalize(text: str, cfg: NormalizeConfig = DEFAULT_CONFIG) -> str:
    if cfg.nfkc:
        text = unicodedata.normalize("NFKC", text)
    text = unicodedata.normalize("NFC", text)
    text = _BIDI.sub("", text)
    if cfg.letter_variants:
        text = text.translate(LETTER_MAP)
    if cfg.strip_tatweel:
        text = text.replace("\u0640", "")
    if cfg.strip_diacritics:
        text = _DIACRITICS.sub("", text)
    if cfg.digits_to_ascii:
        text = text.translate(ARABIC_INDIC).translate(PERSIAN_INDIC)
    if cfg.zwnj == "remove":
        text = text.replace("\u200c", "")
    elif cfg.zwnj == "space":
        text = text.replace("\u200c", " ")
    if cfg.strip_zwj:
        text = text.replace("\u200d", "")
    return _WS.sub(" ", text).strip()


_SENT = re.compile(r"(?<=[۔؟!?])\s+|(?<=[^\d]\.)\s+")
_ABBREV = {"dr.", "mr.", "mrs.", "ms.", "prof.", "st.", "vs.", "etc."}


def split_sentences(text: str) -> list[str]:
    """Split on the Urdu full stop, question marks, '!' and non-decimal full stops.

    Known limitation: English abbreviations beyond the small list above may split early.
    """
    parts = [s.strip() for s in _SENT.split(text) if s.strip()]
    merged: list[str] = []
    for p in parts:
        if merged and merged[-1].lower().split()[-1] in _ABBREV:
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)
    return merged