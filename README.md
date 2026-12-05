# Urdu-RAG Framework

**A typology-informed retrieval and evaluation framework for Urdu RAG. Research in progress.**

[![CI](https://github.com/Aly-sher/Urdu-rag-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/Aly-sher/Urdu-rag-framework/actions)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

> **Status: no published results yet.** The retrieval, evaluation and text-processing core is implemented and tested.
> Continual pre-training and bi-encoder training are experimental and have not been run at meaningful scale.
> The only benchmark in the repo is a 5-query smoke test. There is no paper. Run `urdu-rag status` for the live list.

## Why this exists

Generic RAG tooling fails quietly on Urdu: letter variants (Arabic *yeh/kaf/heh* typed for Urdu forms), optional diacritics,
two digit systems, PDF text that arrives as presentation-form glyphs, inconsistent spacing, Roman-Urdu queries, and tokenizers that
spend several tokens per word. This project makes each of those a switchable, tested, ablatable step, and pairs it with an evaluation
harness that reports confidence intervals instead of single numbers.

## Two tracks

* **Track A (core, implemented): retrieval and evaluation.** Normalisation, passage chunking, decontamination, BM25 / dense / hybrid
  retrieval, a benchmark format with a frozen-test fingerprint, ranking metrics with bootstrap CIs and paired tests, grounded
  generation with deterministic abstention and citation checks.
* **Track B (experimental): typology-informed adaptation.** Typological distance between languages, tokenizer training, embedding
  initialisation for a replaced tokenizer, LoRA continual pre-training. The typology-*informed* initialisation (WECHSEL-style) is
  **planned, not implemented**. What exists is a real `mean` vs `random` initialisation comparison to serve as its baseline.

## Component status

| Component | Status |
|---|---|
| Urdu normalisation, tokeniser, sentence splitter | implemented and tested |
| Passage chunking, corpus I/O, Wikipedia fetch (random sample) | implemented (fetch needs network) |
| Decontamination (normalised n-grams), query-leakage guard | implemented and tested |
| Benchmark format, loader, validator, frozen-test fingerprint | implemented and tested |
| BM25 (native), dense (pluggable, cached), RRF hybrid | implemented and tested (real dense models need `[ml]`) |
| Recall@k, MRR@10, nDCG@10, bootstrap CIs, paired bootstrap | implemented and tested |
| BM25 hard-negative mining with false-negative filters | implemented and tested |
| Data pipeline: quality gate, language check, exact and near dedup, PII scrub, chunking, funnel report, manifest | implemented and tested (heuristic language ID; see limitations) |
| Licence register and checker | implemented (register rows are drafts: a person must verify each) |
| Typology distances (features observed in both languages only) | implemented and tested |
| Tokenizer training, fertility (tokens per word) | implemented and tested |
| Embedding init: `random`, `mean` (subword-mean) | numpy parts tested; torch wrapper experimental |
| LoRA setup, continual pre-training, bi-encoder training | **experimental, not run in CI** |
| Grounded generation (prompt, abstention, citation checks) | implemented and tested (LLM call needs `[ml]`) |
| Lexical groundedness proxy | implemented, **a proxy, not faithfulness** |
| Cross-encoder reranker | planned |
| WECHSEL / typology-informed initialisation | planned |
| NLI-based faithfulness evaluation | planned |
| Human-verified Urdu benchmark (300+ questions) | planned |

## Install

```bash
git clone https://github.com/Aly-sher/Urdu-rag-framework.git && cd Urdu-rag-framework
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,tok,typology]"                    # light: tests, BM25, evaluation, typology. No torch.
pip install -e ".[ml]"                                  # add for dense retrieval, training, generation, data download
pytest -q
```

## Quickstart (works offline, light install)

```console
$ urdu-rag retrieve "پاکستان کا قومی کھیل کیا ہے؟" --corpus data/benchmark_pilot/corpus.jsonl -k 2
1. [p1_pos] score=5.139  پاکستان کا قومی کھیل ہاکی ہے۔
2. [p1_neg] score=2.066  کرکٹ پاکستان میں سب سے زیادہ دیکھا جانے والا کھیل ہے۔

$ urdu-rag evaluate-retrieval --benchmark-dir data/benchmark_pilot
queries evaluated: 5 (skipped, no relevant docs: 0)
...
WARNING: fewer than 30 queries. Intervals are very wide; treat as a smoke test, not evidence.

$ urdu-rag check-groundedness "علامہ اقبال لاہور میں پیدا ہوئے۔" "علامہ اقبال 9 نومبر 1877 کو سیالکوٹ میں پیدا ہوئے۔"
score=0.75 fully_supported=False unsupported=['لاہور']
```

The pilot corpus has 10 documents, so near-perfect scores there mean nothing. The commands are real: they evaluate whatever run or
benchmark you give them.

## Commands

| Command | What it does |
|---|---|
| `status` | Implemented / experimental / planned list |
| `normalize-text TEXT` | Show normalised and tokenised text |
| `fetch-data` | Random sample of Urdu Wikipedia, filtered and chunked into passages (needs `[ml]`, network) |
| `decontaminate` | Drop passages sharing an n-gram with evaluation text (after normalisation) |
| `fetch-hf` | Seeded, bounded sample from a Hugging Face dataset, tagged with source id and licence (needs `[ml]`, network) |
| `clean` | Quality gate, language ID, exact dedup, PII scrub, normalise, chunk, near-dedup; writes passages, funnel, audit sample, manifest |
| `dedup`, `scrub-pii` | The dedup and PII stages on their own |
| `data-report` | Counts, length distribution, source and licence mix, cleaning funnel |
| `validate-licences`, `check-licences` | Validate `docs/licence_register.csv`; require a register row for every source in a passages file |
| `validate-benchmark DIR` | Structural checks and frozen-test fingerprint |
| `retrieve QUERY` | Top-k passages with `--method bm25|dense|hybrid` |
| `evaluate-retrieval` | Metrics with bootstrap CIs for a benchmark + method, or for `--run-file` + `--qrels-file` |
| `evaluate-baseline` | BM25 vs off-the-shelf dense on the same queries with a paired bootstrap test (needs `[ml]`) |
| `mine-hard-negatives` | BM25 hard negatives from `--pairs-file` (query, positive, optional answer), excluding likely false negatives |
| `train-retriever` | InfoNCE bi-encoder training; refuses if any benchmark query is in the training data (experimental) |
| `align-typology` | Rank anchor languages by typological distance to Urdu |
| `train-tokenizer` | BPE tokenizer training, reports fertility |
| `setup-lora`, `train-cpt` | LoRA and continual pre-training; `--init-strategy mean|random`, `--smoke-test` (experimental) |
| `check-groundedness` | Lexical proxy: lists answer words absent from the context |
| `generate` | Retrieve, then answer or abstain; `--no-llm` prints the prompt only |

## Data pipeline

```
fetch-hf -> clean (quality -> language -> exact dedup -> PII -> normalise -> chunk -> near dedup) -> data-report -> check-licences
```

`urdu-rag clean` writes `passages.jsonl`, `funnel.json` (documents in and out per stage, with reasons), `removed_sample.jsonl`
(for the native-speaker audit) and `manifest.json` (input and output hashes, config, version). Identical input gives identical output.
`make fetch clean report licences` runs the whole chain. The plan, thresholds and audit protocol are in the project's data roadmap.

What the pipeline can and cannot do:

* The language check is a function-word heuristic (Urdu vs Persian, Arabic, Shahmukhi Punjabi). It is a first filter; plug a trained model into the
  `LangID` protocol for production.
* Reversed PDF text is repaired when letters are reversed (function-word evidence) and, separately, when word order is reversed (terminal
  punctuation or auxiliary-verb position). Both are heuristics; every repair is counted in the funnel for audit.
* PII scrubbing covers phone numbers, CNICs, emails and IBANs in ASCII, Arabic-Indic and Persian digits. It does **not** find names or street
  addresses. Review a sample by hand.
* Every source needs a row in `docs/licence_register.csv` before use. Rows are drafts until a person marks them verified.

## Benchmark format

`corpus.jsonl` (`id`, `text`), `queries.jsonl` (`qid`, `query`, `split` dev|test, `answerable`, `type`), `qrels.jsonl` (`qid`,
`doc_id`, `rel`), `meta.json`. Freeze the test split by recording `benchmark_fingerprint` as `test_sha256` in `meta.json`;
`validate-benchmark` then fails if a test query or label changes. `data/benchmark_pilot/` is 5 author-written queries with one
annotator and no test split: a smoke test only.

## Early observation (not a result)

`urdu-rag align-typology` uses URIEL feature vectors through the `lang2vec` package, comparing only features observed for both
languages (about 45 to 48 percent of the 131 syntax and phonology features):

| Anchor | Mean abs. difference | Co-observed features |
|---|---|---|
| Punjabi (`pan`) | 0.048 | 62 |
| Hindi (`hin`) | 0.056 | 63 |
| Persian (`fas`) | 0.203 | 59 |
| English (`eng`) | 0.265 | 63 |
| Arabic (`ara`) | 0.463 | 58 |

Hindi and Punjabi are nearly tied, so "Hindi is the closest language" depends on which anchors are compared and has no
significance test. Arabic and Persian share Urdu's script yet are typologically far, which is why script and typology are kept
separate. The `lang2vec` package ships the original URIEL data; check whether you are using URIEL+ before naming it in a paper.
Whether typological distance predicts a useful embedding donor is an open experiment here, not a finding.

## Known limitations

* The pilot benchmark is tiny, single-annotator, and has no test split. No retrieval or generation results are claimed.
* The groundedness proxy is lexical: a verbatim copy scores 1.0 and valid paraphrases are flagged. Use its `unsupported` list, not the score.
* The stopword list is a seed list; have a native speaker review it. Negation (`نہیں`) is deliberately not a stopword.
* The sentence splitter handles a small abbreviation list; other English abbreviations may split early.
* `train-cpt`, `setup-lora`, `train-retriever`, dense retrieval with real models, generation with an LLM and the Wikipedia fetch need
  `[ml]`, model downloads and ideally a GPU. They are not exercised in CI.
* `lang2vec` pins `setuptools<81` (it imports `pkg_resources`) and installs a stray `lang2vec.py` into `bin/`; the code works around the latter.

## Roadmap

1. Build the 300+ question human-verified Urdu benchmark (guidelines, two annotators, agreement, frozen test split).
2. Baselines and ablations: normalisation rules, chunking, BM25 vs dense vs hybrid, reranking, with confidence intervals.
3. Trained bi-encoder vs strong off-the-shelf baselines (it may not win; report either way).
4. Grounding: NLI-based faithfulness, citation precision, abstention accuracy.
5. Track B: WECHSEL-style / typology-informed initialisation against the `mean` and `random` baselines, with eval loss at real scale.

## Citation

There is no paper yet. Cite the software using `CITATION.cff`.

## License

MIT. See `LICENSE`. Text derived from Wikipedia is CC BY-SA 4.0; the fetch command records this in each passage's `license` field.