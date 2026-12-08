"""Convert LEGAL-UQA dataset to urdu-rag benchmark format."""
import json
from pathlib import Path

from urdu_rag.text.normalize import normalize

RAW_TRAIN = Path("data/raw/legal_uqa_train.jsonl")
RAW_VAL = Path("data/raw/legal_uqa_val.jsonl")
OUT_DIR = Path("data/benchmark_v1")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load raw data
train_rows = [json.loads(line) for line in open(RAW_TRAIN, encoding="utf-8")]
val_rows = [json.loads(line) for line in open(RAW_VAL, encoding="utf-8")]
all_rows = train_rows + val_rows

print(f"Loaded {len(all_rows)} total examples (Train: {len(train_rows)}, Val: {len(val_rows)})")

# Extract unique passages (corpus) and build qrels
corpus_ids = []
corpus_texts = []
passage_map = {}  # context -> id
queries = []
qrels_lines = []  # Changed to a list of lines for JSONL format

for i, row in enumerate(all_rows):
    ctx = normalize(row["context_urdu"])
    qid = f"legal_q{i}"
    
    # Add passage to corpus if new
    if ctx not in passage_map:
        pid = f"legal_p{len(corpus_ids)}"
        passage_map[ctx] = pid
        corpus_ids.append(pid)
        corpus_texts.append(ctx)
    
    pid = passage_map[ctx]
    query_text = normalize(row["question_urdu"])
    
    # Split: use original train/val split
    split = "dev" if i < len(train_rows) else "test"
    
    queries.append({
        "qid": qid,
        "query": query_text,
        "split": split,
        "answerable": True,
        "type": "factoid"
    })
    
    # LEGAL-UQA provides exact answer spans, so we give it a high relevance score (2)
    qrels_lines.append({"qid": qid, "doc_id": pid, "rel": 2})

# Save benchmark files
with open(OUT_DIR / "corpus.jsonl", "w", encoding="utf-8") as f:
    for pid, text in zip(corpus_ids, corpus_texts):
        f.write(json.dumps({"id": pid, "text": text}, ensure_ascii=False) + "\n")

with open(OUT_DIR / "queries.jsonl", "w", encoding="utf-8") as f:
    for q in queries:
        f.write(json.dumps(q, ensure_ascii=False) + "\n")

# Save qrels as JSONL (one line per query-doc pair)
with open(OUT_DIR / "qrels.jsonl", "w", encoding="utf-8") as f:
    for qrel in qrels_lines:
        f.write(json.dumps(qrel, ensure_ascii=False) + "\n")

with open(OUT_DIR / "meta.json", "w", encoding="utf-8") as f:
    json.dump({
        "name": "urdu-rag-benchmark-v1",
        "description": "LEGAL-UQA (Pakistan Constitution QA)",
        "source": "LEGAL-UQA (Faisal & Yousaf, 2024)",
        "licence": "CC BY-SA 4.0",
        "n_queries": len(queries),
        "n_corpus": len(corpus_ids),
        "dev_count": sum(1 for q in queries if q["split"] == "dev"),
        "test_count": sum(1 for q in queries if q["split"] == "test")
    }, f, ensure_ascii=False, indent=2)

print(f"✅ Saved {len(queries)} queries, {len(corpus_ids)} passages, and {len(qrels_lines)} qrels to {OUT_DIR}")
print(f"   Dev: {sum(1 for q in queries if q['split'] == 'dev')}")
print(f"   Test: {sum(1 for q in queries if q['split'] == 'test')}")
