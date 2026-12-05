"""Benchmark directory format, loader and validator.

benchmark_dir/
  corpus.jsonl    {"id", "text"}
  queries.jsonl   {"qid", "query", "split": "dev"|"test", "answerable": bool, "type": str}
  qrels.jsonl     {"qid", "doc_id", "rel": int}
  meta.json       {"name", "version", "language", "license", "annotation", "test_sha256" (optional)}
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from urdu_rag.core.corpus import read_jsonl
from urdu_rag.text.tokenize import tokenize


@dataclass
class Benchmark:
    corpus_ids: list[str]
    corpus_texts: list[str]
    queries: list[dict]
    qrels: dict[str, dict[str, int]]
    meta: dict = field(default_factory=dict)

    def split(self, name: str) -> list[dict]:
        return [q for q in self.queries if q.get("split") == name]

    def answerable(self, queries: list[dict]) -> list[dict]:
        return [q for q in queries if q.get("answerable", True) and self.qrels.get(q["qid"])]


def load_benchmark(directory: Path | str) -> Benchmark:
    d = Path(directory)
    corpus = list(read_jsonl(d / "corpus.jsonl"))
    queries = list(read_jsonl(d / "queries.jsonl"))
    qrels: dict[str, dict[str, int]] = {}
    for r in read_jsonl(d / "qrels.jsonl"):
        qrels.setdefault(r["qid"], {})[r["doc_id"]] = int(r.get("rel", 1))
    meta_path = d / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return Benchmark([str(c["id"]) for c in corpus], [c["text"] for c in corpus], queries, qrels, meta)


def benchmark_fingerprint(b: Benchmark) -> str:
    """Stable hash of the frozen test split (queries + qrels). Record it in meta.json and in the repo."""
    rows = []
    for q in sorted(b.split("test"), key=lambda x: x["qid"]):
        rows.append([q["qid"], q["query"], sorted(b.qrels.get(q["qid"], {}).items())])
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def validate_benchmark(b: Benchmark) -> list[str]:
    """Return a list of problems (empty list = valid)."""
    problems: list[str] = []
    if len(set(b.corpus_ids)) != len(b.corpus_ids):
        problems.append("duplicate corpus ids")
    ids = set(b.corpus_ids)
    qids = [q["qid"] for q in b.queries]
    if len(set(qids)) != len(qids):
        problems.append("duplicate query ids")
    for q in b.queries:
        if q.get("split") not in {"dev", "test"}:
            problems.append(f"{q['qid']}: split must be 'dev' or 'test'")
        if q.get("answerable", True) and not b.qrels.get(q["qid"]):
            problems.append(f"{q['qid']}: answerable but has no qrels")
        if not q.get("answerable", True) and b.qrels.get(q["qid"]):
            problems.append(f"{q['qid']}: marked unanswerable but has qrels")
    for qid, docs in b.qrels.items():
        if qid not in set(qids):
            problems.append(f"qrels reference unknown query {qid}")
        for did in docs:
            if did not in ids:
                problems.append(f"qrels reference unknown doc {did}")
    seen: dict[str, str] = {}
    for q in b.queries:
        key = " ".join(tokenize(q["query"], remove_stopwords=False))
        if key in seen and seen[key] != q.get("split"):
            problems.append(f"query appears in both dev and test: {q['qid']}")
        seen.setdefault(key, q.get("split"))
    expected = b.meta.get("test_sha256")
    if expected and expected != benchmark_fingerprint(b):
        problems.append("test split fingerprint does not match meta.json (was the frozen test set modified?)")
    return problems