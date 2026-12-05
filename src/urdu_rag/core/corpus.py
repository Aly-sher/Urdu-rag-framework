"""Corpus utilities: JSONL I/O, sentence-aware passage chunking, optional Wikipedia fetch.

The original pipeline wrote whole articles (up to ~50k characters) one per line and used them as
retrieval units. Retrieval units must be passages that an encoder can read, so articles are chunked here.
"""
from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Iterable, Iterator

from urdu_rag.text.normalize import normalize, split_sentences

logger = logging.getLogger(__name__)
WIKIPEDIA_LICENSE = "CC BY-SA 4.0 (Wikipedia contributors); attribution and share-alike apply to derived text"


def write_jsonl(path: Path | str, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path | str) -> Iterator[dict]:
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{i}: invalid JSON ({exc})") from exc


def load_passages(path: Path | str) -> tuple[list[str], list[str]]:
    """Return (ids, texts) from a passages JSONL with fields id and text."""
    ids, texts, seen = [], [], set()
    for r in read_jsonl(path):
        if "id" not in r or "text" not in r:
            raise ValueError("each passage needs 'id' and 'text'")
        if r["id"] in seen:
            raise ValueError(f"duplicate passage id: {r['id']}")
        seen.add(r["id"])
        ids.append(str(r["id"]))
        texts.append(r["text"])
    return ids, texts


def chunk_text(text: str, max_chars: int = 500, min_chars: int = 60) -> list[str]:
    """Pack whole sentences into passages of at most ~max_chars characters (never splits mid-sentence
    unless a single sentence exceeds max_chars). Trailing fragments shorter than min_chars merge into the previous passage."""
    sents = split_sentences(" ".join(text.split()))
    chunks: list[str] = []
    cur = ""
    for s in sents:
        if cur and len(cur) + 1 + len(s) > max_chars:
            chunks.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        if chunks and len(cur) < min_chars:
            chunks[-1] = f"{chunks[-1]} {cur}"
        else:
            chunks.append(cur)
    return chunks


def passages_from_articles(articles: Iterable[dict], max_chars: int = 500) -> Iterator[dict]:
    for a in articles:
        base = str(a.get("id", a.get("title", "doc")))
        for i, ch in enumerate(chunk_text(a["text"], max_chars=max_chars)):
            yield {"id": f"{base}#{i}", "text": ch, "title": a.get("title", ""), "url": a.get("url", ""),
                   "license": WIKIPEDIA_LICENSE}


def fetch_wikipedia_passages(out_path: Path | str, max_articles: int = 500, seed: int = 0,
                             max_chars: int = 500, min_urdu_ratio: float = 0.6) -> int:
    """Download a RANDOM sample of Urdu Wikipedia articles, filter, chunk into passages, write JSONL.

    Requires `pip install urdu-rag[ml]` (the `datasets` library) and network access. The original code
    took the first N rows (not a random sample) and did not chunk.
    """
    from datasets import load_dataset  # lazy: keep the core package light

    from urdu_rag.core.data_processor import UrduDataProcessor

    logger.info("Loading wikimedia/wikipedia 20231101.ur ...")
    ds = load_dataset("wikimedia/wikipedia", "20231101.ur", split="train")
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    proc = UrduDataProcessor()
    articles = []
    for i in idx:
        row = ds[i]
        text = normalize(row["text"].replace("\n", " "))
        if len(text) < 200 or not proc.filter_by_urdu_heuristic([text], threshold=min_urdu_ratio):
            continue
        articles.append({"id": row.get("id", i), "title": row.get("title", ""), "url": row.get("url", ""), "text": text})
        if len(articles) >= max_articles:
            break
    n = write_jsonl(out_path, passages_from_articles(articles, max_chars))
    logger.info("Wrote %d passages from %d articles to %s (seed=%d)", n, len(articles), out_path, seed)
    return n