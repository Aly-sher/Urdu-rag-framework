"""Single source of truth for what is implemented. Printed by `urdu-rag status` and mirrored in the README."""

IMPLEMENTED, EXPERIMENTAL, PLANNED = "implemented+tested", "experimental (not run in CI)", "planned"

COMPONENTS = [
    ("Urdu normalisation, tokeniser, sentence split", IMPLEMENTED, "urdu_rag.text"),
    ("Passage chunking and corpus I/O", IMPLEMENTED, "core/corpus.py"),
    ("Wikipedia fetch (random sample, chunked)", EXPERIMENTAL, "core/corpus.py (needs network + datasets)"),
    ("Decontamination (normalised n-grams) and query-leakage guard", IMPLEMENTED, "core/data_processor.py"),
    ("Benchmark format, loader, validator, frozen-test fingerprint", IMPLEMENTED, "core/benchmark.py"),
    ("BM25 retriever (native, never-negative IDF)", IMPLEMENTED, "core/retrieval.py"),
    ("Dense retriever (pluggable encoder, cached) and RRF hybrid", IMPLEMENTED, "core/retrieval.py (real models need urdu-rag[ml])"),
    ("Ranking metrics, bootstrap CIs, paired test", IMPLEMENTED, "core/evaluation.py"),
    ("BM25 hard-negative mining with false-negative filters", IMPLEMENTED, "core/hard_negatives.py"),
    ("Typology distances (observed features only)", IMPLEMENTED, "core/typology.py (needs lang2vec)"),
    ("Procrustes alignment (guarded)", IMPLEMENTED, "core/typology.py"),
    ("BPE tokenizer training and fertility", IMPLEMENTED, "core/tokenization.py (needs tokenizers)"),
    ("Embedding init: random and subword-mean", IMPLEMENTED, "core/embedding_init.py (numpy parts); torch wrapper experimental"),
    ("LoRA setup and continual pre-training", EXPERIMENTAL, "core/model_setup.py, core/cpt_trainer.py"),
    ("Bi-encoder InfoNCE training", EXPERIMENTAL, "core/retrieval_trainer.py"),
    ("Grounded generation (prompt, abstention, citation checks)", IMPLEMENTED, "core/generation.py (LLM call needs urdu-rag[ml])"),
    ("Lexical groundedness proxy", IMPLEMENTED, "core/evaluation.py (a proxy, not faithfulness)"),
    ("Cross-encoder reranker", PLANNED, "-"),
    ("WECHSEL / typology-informed embedding initialisation", PLANNED, "-"),
    ("NLI-based faithfulness evaluation", PLANNED, "-"),
    ("Human-verified Urdu benchmark (300+ questions)", PLANNED, "data/benchmark_pilot is a 5-query smoke test"),
]