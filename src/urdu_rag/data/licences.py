"""Licence register: every data source needs a row before it enters the pipeline (roadmap section 5)."""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from urdu_rag.core.corpus import read_jsonl

COLUMNS = ["source_id", "name", "url", "licence", "redistribution", "attribution", "retrieved_on", "verified", "notes"]
REDISTRIBUTION = {"yes", "no", "share-alike", "attribution", "unknown"}


def load_register(path: Path | str) -> dict[str, dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {r["source_id"]: r for r in rows}


def validate_register(path: Path | str) -> list[str]:
    problems: list[str] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            return [f"missing columns: {missing}"]
        seen: set[str] = set()
        for i, r in enumerate(reader, start=2):
            sid = r["source_id"].strip()
            if not sid:
                problems.append(f"row {i}: empty source_id")
            if sid in seen:
                problems.append(f"row {i}: duplicate source_id {sid}")
            seen.add(sid)
            if r["redistribution"] not in REDISTRIBUTION:
                problems.append(f"row {i} ({sid}): redistribution must be one of {sorted(REDISTRIBUTION)}")
            if r["verified"] not in {"yes", "no"}:
                problems.append(f"row {i} ({sid}): verified must be yes or no")
            if not r["licence"].strip():
                problems.append(f"row {i} ({sid}): licence is empty")
    return problems


def check_passages(passages_path: Path | str, register_path: Path | str) -> dict:
    """Report sources in a passages file that lack a register row, and what may be redistributed."""
    reg = load_register(register_path)
    counts = Counter(r.get("source", "") for r in read_jsonl(passages_path))
    unregistered = sorted(s for s in counts if s not in reg)
    blocked = sorted(s for s in counts if s in reg and reg[s]["redistribution"] in {"no", "unknown"})
    unverified = sorted(s for s in counts if s in reg and reg[s]["verified"] != "yes")
    return {"passages_per_source": dict(counts), "unregistered": unregistered,
            "not_redistributable_or_unknown": blocked, "unverified": unverified,
            "ok_to_publish": not unregistered and not blocked and not unverified}