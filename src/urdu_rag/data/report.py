"""Data report: counts, length distribution, source and licence mix, and the cleaning funnel."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from urdu_rag.core.corpus import read_jsonl
from urdu_rag.text.tokenize import tokenize


def data_report(passages_path: Path | str, funnel_path: Path | str | None = None) -> dict:
    rows = list(read_jsonl(passages_path))
    if not rows:
        return {"n_passages": 0}
    chars = np.array([len(r["text"]) for r in rows])
    toks = np.array([len(tokenize(r["text"], remove_stopwords=False)) for r in rows])
    edges = [0, 100, 200, 300, 400, 500, 10**9]
    hist = {f"{edges[i]}-{edges[i + 1] if edges[i + 1] < 10**9 else 'inf'}": int(((chars >= edges[i]) & (chars < edges[i + 1])).sum())
            for i in range(len(edges) - 1)}
    rep = {"n_passages": len(rows), "n_documents": len({r.get("doc_id", r["id"]) for r in rows}),
           "chars": {"mean": float(chars.mean()), "median": float(np.median(chars)), "p5": float(np.percentile(chars, 5)),
                     "p95": float(np.percentile(chars, 95))},
           "tokens": {"mean": float(toks.mean()), "total": int(toks.sum())},
           "length_histogram_chars": hist,
           "sources": dict(Counter(r.get("source", "") for r in rows)),
           "licences": dict(Counter(r.get("license", "") for r in rows))}
    if funnel_path and Path(funnel_path).exists():
        rep["funnel"] = json.loads(Path(funnel_path).read_text(encoding="utf-8"))
    return rep


def format_markdown(rep: dict) -> str:
    if rep.get("n_passages", 0) == 0:
        return "No passages."
    out = ["# Data report", "", f"- passages: {rep['n_passages']}  (documents: {rep['n_documents']})",
           f"- characters per passage: mean {rep['chars']['mean']:.0f}, median {rep['chars']['median']:.0f}, "
           f"5th to 95th percentile {rep['chars']['p5']:.0f} to {rep['chars']['p95']:.0f}",
           f"- tokens: {rep['tokens']['total']} total, {rep['tokens']['mean']:.1f} per passage", "", "## Sources and licences", ""]
    out += [f"- {s or '(none)'}: {n}" for s, n in rep["sources"].items()]
    out += [""] + [f"- licence `{lic or '(none)'}`: {n}" for lic, n in rep["licences"].items()]
    if "funnel" in rep:
        out += ["", "## Cleaning funnel", "", "| stage | in | out | removed | reasons for removal | repaired and kept |", "|---|---|---|---|---|---|"]
        for s in rep["funnel"]["stages"]:
            out.append(f"| {s['stage']} | {s['in']} | {s['out']} | {s['removed']} | {s['reasons']} | {s.get('repairs', {})} |")
        if rep["funnel"].get("pii_replacements"):
            out += ["", f"PII replacements: {rep['funnel']['pii_replacements']}"]
    return "\n".join(out)