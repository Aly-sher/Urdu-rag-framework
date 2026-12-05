"""Join queries.jsonl + qrels.jsonl + corpus.jsonl into a pairs file for hard-negative mining.

Only includes queries from the 'dev' split. The 'test' split is reserved for final evaluation
and must NEVER be used for training or mining, to prevent data leakage.
"""
import json
from pathlib import Path

BENCH_DIR = Path("data/benchmark_v1")
OUT_PATH = Path("data/benchmark_v1/pairs.jsonl")

# 1. Load corpus (id -> text)
corpus = {}
with open(BENCH_DIR / "corpus.jsonl", encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        corpus[row["id"]] = row["text"]

# 2. Load qrels (qid -> doc_id with highest relevance)
qrels = {}
with open(BENCH_DIR / "qrels.jsonl", encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        qid = row["qid"]
        doc_id = row["doc_id"]
        rel = int(row.get("rel", 1))
        if qid not in qrels or rel > qrels[qid][1]:
            qrels[qid] = (doc_id, rel)

# 3. Load queries, filter to dev split only, and join with positive passage text
pairs_written = 0
skipped_test = 0
skipped_missing = 0
with open(BENCH_DIR / "queries.jsonl", encoding="utf-8") as fin, \
     open(OUT_PATH, "w", encoding="utf-8") as fout:
    for line in fin:
        q = json.loads(line)
        qid = q["qid"]
        
        # CRITICAL: Skip test queries to prevent data leakage
        if q.get("split") == "test":
            skipped_test += 1
            continue
        
        if qid not in qrels:
            skipped_missing += 1
            continue
        doc_id, _ = qrels[qid]
        if doc_id not in corpus:
            skipped_missing += 1
            continue
        
        pair = {
            "qid": qid,
            "query": q["query"],
            "positive": corpus[doc_id],
        }
        fout.write(json.dumps(pair, ensure_ascii=False) + "\n")
        pairs_written += 1

print(f"✅ Wrote {pairs_written} query/positive pairs to {OUT_PATH}")
print(f"   (reserved {skipped_test} test queries for final evaluation)")
if skipped_missing:
    print(f"   (skipped {skipped_missing} queries with missing qrels or corpus entries)")
