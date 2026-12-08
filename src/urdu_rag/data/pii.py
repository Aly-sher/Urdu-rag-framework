"""Personal-data scrubbing for Pakistani contexts (roadmap stage 8).

Handles ASCII, Arabic-Indic and Persian digits. Covers phone numbers, national ID numbers (CNIC), emails and Pakistani IBANs.
It does NOT find names or street addresses: review a sample by hand and treat this as a safety net, not a guarantee.
Patterns err on the side of removal.
"""
from __future__ import annotations

import re
from collections import Counter

D = "[0-9\u0660-\u0669\u06F0-\u06F9]"


def dg(digits: str) -> str:
    """Regex for a fixed digit string where each digit may be written in ASCII, Arabic-Indic or Persian form."""
    return "".join(f"[{c}{chr(0x0660 + int(c))}{chr(0x06F0 + int(c))}]" for c in digits)


_NB = f"(?<!{D})"       # not preceded by a digit
_NA = f"(?!{D})"        # not followed by a digit

_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("IBAN", re.compile(r"\bPK\d{2}[A-Z]{4}\d{16}\b")),
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("CNIC", re.compile(f"{_NB}{D}{{5}}-{D}{{7}}-{D}{_NA}|{_NB}{D}{{13}}{_NA}")),
    ("PHONE", re.compile(f"{_NB}(?:\\+|{dg('00')}){dg('92')}[\\s-]?\\(?{dg('0')}?\\)?{dg('3')}{D}{{2}}[\\s-]?{D}{{7}}{_NA}")),
    ("PHONE", re.compile(f"{_NB}{dg('03')}{D}{{2}}[\\s-]?{D}{{7}}{_NA}")),
    ("PHONE", re.compile(f"{_NB}{dg('0')}{D}{{2,3}}[\\s-]{D}{{6,8}}{_NA}")),
]


def scrub(text: str) -> tuple[str, Counter]:
    """Return (text with [EMAIL]/[PHONE]/[CNIC]/[IBAN] placeholders, counts of replacements)."""
    counts: Counter = Counter()
    for label, pat in _PATTERNS:
        text, n = pat.subn(f"[{label}]", text)
        counts[label] += n
    return text, +counts