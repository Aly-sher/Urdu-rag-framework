"""End-to-end cleaning pipeline: documents -> passages, with a funnel report and a manifest (roadmap stages 3 to 9).

Input JSONL (one document per line): id, text, source, license (optional url).
Outputs in the output directory:
  passages.jsonl        cleaned, normalised, chunked passages with provenance
  funnel.json           in/out counts and removal reasons per stage
  removed_sample.jsonl  up to 50 removed items per stage, for the native-speaker audit
  manifest.json         input hash, config, code version, counts, output hash
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import urdu_rag
from urdu_rag.core.corpus import chunk_text, read_jsonl, write_jsonl
from urdu_rag.data.dedup import dedup_exact, near_duplicates
from urdu_rag.data.langid import HeuristicLangID, LangID
from urdu_rag.data.pii import scrub
from urdu_rag.data.quality import QualityConfig, assess
from urdu_rag.text.normalize import normalize


@dataclass
class CleanConfig:
    quality: QualityConfig = field(default_factory=QualityConfig)
    keep_unknown_language: bool = False
    chunk: bool = True
    max_chars: int = 500
    min_passage_chars: int = 40
    scrub_pii: bool = True
    near_dup_threshold: float = 0.8
    near_dedup: bool = True
    sample_removed: int = 50


@dataclass
class Stage:
    name: str
    n_in: int = 0
    n_out: int = 0
    reasons: Counter = field(default_factory=Counter)      # why items were REMOVED (one item can have several reasons)
    repairs: Counter = field(default_factory=Counter)      # items that were fixed and kept

    def as_dict(self) -> dict:
        d = {"stage": self.name, "in": self.n_in, "out": self.n_out, "removed": self.n_in - self.n_out, "reasons": dict(self.reasons)}
        if self.repairs:
            d["repairs"] = dict(self.repairs)
        return d


@dataclass
class CleanResult:
    passages: list[dict]
    stages: list[Stage]
    removed_sample: list[dict]
    pii_counts: Counter

    def funnel(self) -> dict:
        return {"stages": [s.as_dict() for s in self.stages], "pii_replacements": dict(self.pii_counts)}


def clean_documents(docs: Iterable[dict], cfg: CleanConfig | None = None, langid: LangID | None = None) -> CleanResult:
    cfg = cfg or CleanConfig()
    langid = langid or HeuristicLangID()
    removed_sample: list[dict] = []
    per_stage_sampled: Counter = Counter()

    def note(stage: str, doc_id: str, reason: str, text: str) -> None:
        if per_stage_sampled[stage] < cfg.sample_removed:
            per_stage_sampled[stage] += 1
            removed_sample.append({"stage": stage, "id": doc_id, "reason": reason, "text": text[:300]})

    docs = list(docs)
    s_q, s_l, s_d, s_c, s_p, s_n = (Stage("quality_gate"), Stage("language_id"), Stage("exact_dedup_docs"),
                                     Stage("chunk_to_passages"), Stage("passage_min_length"), Stage("near_dedup_passages"))
    s_q.n_in = len(docs)

    # 1. quality gate (with reversed-text repair and presentation-form folding)
    survivors: list[dict] = []
    for d in docs:
        rep = assess(d["text"], cfg.quality)
        if not rep.ok:
            for r in rep.reasons:
                s_q.reasons[r] += 1
            note("quality_gate", d["id"], ",".join(rep.reasons), d["text"])
            continue
        for r in rep.repairs:
            s_q.repairs[r] += 1
        survivors.append({**d, "text": rep.text})
    s_q.n_out, s_l.n_in = len(survivors), len(survivors)

    # 2. language id
    kept = []
    for d in survivors:
        lang = langid.predict(d["text"])
        if lang.label == "urdu" or (lang.label == "unknown" and cfg.keep_unknown_language):
            kept.append(d)
        else:
            s_l.reasons[f"lang:{lang.label}"] += 1
            note("language_id", d["id"], f"lang:{lang.label}", d["text"])
    s_l.n_out, s_d.n_in = len(kept), len(kept)

    # 3. exact duplicates at document level
    keep_idx, drop_idx = dedup_exact([d["text"] for d in kept])
    for i in drop_idx:
        s_d.reasons["exact_duplicate"] += 1
        note("exact_dedup_docs", kept[i]["id"], "exact_duplicate", kept[i]["text"])
    kept = [kept[i] for i in keep_idx]
    s_d.n_out, s_c.n_in = len(kept), len(kept)

    # 4. PII scrub, then normalise, then chunk
    pii_counts: Counter = Counter()
    passages: list[dict] = []
    for d in kept:
        text = d["text"]
        if cfg.scrub_pii:
            text, c = scrub(text)
            pii_counts.update(c)
        text = normalize(text.replace("\n", " "))
        pieces = chunk_text(text, cfg.max_chars, cfg.min_passage_chars) if cfg.chunk else [text]
        for i, ch in enumerate(pieces):
            passages.append({"id": f"{d['id']}#{i}", "text": ch, "doc_id": str(d["id"]), "source": d.get("source", ""),
                             "license": d.get("license", ""), "url": d.get("url", ""), "chars": len(ch)})
    s_c.n_out, s_p.n_in = len(passages), len(passages)

    # 5. passage length
    long_enough = []
    for p in passages:
        if p["chars"] >= cfg.min_passage_chars:
            long_enough.append(p)
        else:
            s_p.reasons["too_short"] += 1
            note("passage_min_length", p["id"], "too_short", p["text"])
    passages = long_enough
    s_p.n_out, s_n.n_in = len(passages), len(passages)

    # 6. near duplicates at passage level
    if cfg.near_dedup and passages:
        dropped = set(near_duplicates([p["text"] for p in passages], cfg.near_dup_threshold))
        for i in sorted(dropped):
            s_n.reasons["near_duplicate"] += 1
            note("near_dedup_passages", passages[i]["id"], "near_duplicate", passages[i]["text"])
        passages = [p for i, p in enumerate(passages) if i not in dropped]
    s_n.n_out = len(passages)
    return CleanResult(passages, [s_q, s_l, s_d, s_c, s_p, s_n], removed_sample, pii_counts)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def clean_file(in_path: Path | str, out_dir: Path | str, cfg: CleanConfig | None = None, langid: LangID | None = None) -> dict:
    cfg = cfg or CleanConfig()
    in_path, out_dir = Path(in_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    docs = list(read_jsonl(in_path))
    for d in docs:
        if "id" not in d or "text" not in d:
            raise ValueError("every input document needs 'id' and 'text'")
    res = clean_documents(docs, cfg, langid)
    write_jsonl(out_dir / "passages.jsonl", res.passages)
    write_jsonl(out_dir / "removed_sample.jsonl", res.removed_sample)
    (out_dir / "funnel.json").write_text(json.dumps(res.funnel(), ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {"urdu_rag_version": urdu_rag.__version__, "input": str(in_path), "input_sha256": _sha256_file(in_path),
                "config": asdict(cfg), "n_documents_in": len(docs), "n_passages_out": len(res.passages),
                "output_sha256": _sha256_file(out_dir / "passages.jsonl")}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest