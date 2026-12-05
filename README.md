# Urdu-RAG Framework

**A rigorous, typology-informed retrieval and evaluation framework for low-resource Urdu.**

[![CI](https://github.com/Aly-sher/Urdu-rag-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/Aly-sher/Urdu-rag-framework/actions)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

> **Current status.** The text-processing, data-cleaning, retrieval and evaluation core is implemented and covered by automated tests.
> The repository includes a leakage-controlled **619-query evaluation benchmark** (`data/benchmark_v1`, derived from LEGAL-UQA) with a frozen
> 124-query test split, and every metric is reported with bootstrap confidence intervals. A custom Urdu BPE tokenizer and a bi-encoder
> training pipeline with hard-negative mining are implemented. *Scaling dense retrieval and evaluating hybrid (RRF) retrieval are the
> active areas of development.* There is no paper yet. Run `urdu-rag status` for the live component list.

## Contents

- [Why this exists](#why-this-exists)
- [Two tracks](#two-tracks)
- [Results at a glance](#results-at-a-glance)
- [Component status](#component-status)
- [Install](#install)
- [Quickstart](#quickstart)
- [Commands](#commands)
- [Data pipeline](#data-pipeline)
- [Benchmarks](#benchmarks)
- [Tokenizer](#tokenizer)
- [Early observation: typology](#early-observation-typology-not-a-result)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)
- [Development](#development)
- [Data sources and acknowledgements](#data-sources-and-acknowledgements)
- [Citation](#citation)
- [License](#license)

## Why this exists

Generic RAG tooling fails quietly on Urdu: letter variants (Arabic *yeh/kaf/heh* typed for Urdu forms), optional diacritics, two digit
systems, PDF text that arrives as presentation-form glyphs, inconsistent spacing, Roman Urdu queries, and tokenizers that spend several
tokens per word. This project makes each of those a switchable, tested, ablatable step, and pairs it with an evaluation harness that
reports confidence intervals instead of single numbers.

## Two tracks

* **Track A (core, implemented): retrieval and evaluation.** Normalisation, passage chunking, decontamination, BM25 / dense / hybrid
  retrieval, a benchmark format with a frozen-test fingerprint, ranking metrics with bootstrap confidence intervals and paired tests,
  grounded generation with deterministic abstention and citation checks.
* **Track B (experimental): typology-informed adaptation.** Typological distance between languages, tokenizer training, embedding
  initialisation for a replaced tokenizer, LoRA continual pre-training. The typology-*informed* initialisation (WECHSEL-style) is
  **planned**. What exists is a real `mean` versus `random` initialisation comparison that serves as its baseline.

## Results at a glance

BM25 baseline (Urdu normaliser, stopword removal, defaults) on the frozen **test split** of `data/benchmark_v1`
(124 queries, 305-passage corpus). Intervals are 95% bootstrap confidence intervals over queries.

| Metric | Mean | 95% CI |
|---|---|---|
| MRR@10 | 0.809 | [0.750, 0.864] |
| Recall@1 | 0.726 | [0.645, 0.806] |
| nDCG@10 | 0.846 | [0.797, 0.892] |

Read these numbers with care:

* The benchmark covers a **single domain** (legal and constitutional text), where BM25 is a very strong baseline because questions share
  vocabulary with the source articles.
* The corpus has **305 passages**, so absolute scores are optimistic compared with open-domain search. Adding distractor passages is planned.
* **Dense and hybrid results are not reported yet.** The bi-encoder training pipeline exists, but no trained model is claimed to beat BM25.

Reproduce:

```bash
urdu-rag validate-benchmark data/benchmark_v1
urdu-rag evaluate-retrieval --benchmark-dir data/benchmark_v1 --split test --method bm25
```

## Component status

| Component | Status |
|---|---|
| Urdu normalisation, tokeniser, sentence splitter | implemented and tested |
| Passage chunking, corpus I/O, Wikipedia fetch (random sample) | implemented (fetch needs network) |
| Decontamination (normalised n-grams), query-leakage guard | implemented and tested |
| Benchmark format, loader, validator, frozen-test fingerprint | implemented and tested |
| `benchmark_v1`: 619 queries from LEGAL-UQA, dev/test split | implemented and validated (single domain; see [Benchmarks](#benchmarks)) |
| BM25 (native), dense (pluggable, cached), RRF hybrid | implemented and tested (real dense models need `[ml]`); hybrid results not yet reported |
| Recall@k, MRR@10, nDCG@10, bootstrap CIs, paired bootstrap | implemented and tested |
| BM25 hard-negative mining with false-negative filters | implemented and tested |
| Bi-encoder training (InfoNCE) with leakage guard | implemented; training needs `[ml]` and is not exercised in CI (the guard is) |
| Data pipeline: quality gate, language check, exact and near dedup, PII scrub, chunking, funnel report, manifest | implemented and tested |
| Licence register and checker | implemented (register rows are drafts: a person must verify each) |
| Typology distances (features observed in both languages only) | implemented and tested |
| Tokenizer training, fertility (tokens per word) | implemented and tested; see [Tokenizer](#tokenizer) |
| Embedding init: `random`, `mean` (subword-mean) | numpy parts tested; torch wrapper experimental |
| LoRA setup, continual pre-training | experimental (needs `[ml]`, not exercised in CI) |
| Grounded generation (prompt, abstention, citation checks) | implemented and tested (LLM call needs `[ml]`) |
| Lexical groundedness proxy | implemented, **a proxy, not faithfulness** |
| Cross-encoder reranker | planned |
| WECHSEL / typology-informed initialisation | planned |
| NLI-based faithfulness evaluation | planned |
| Multi-domain benchmark with pooled relevance judgements and agreement statistics | planned |

## Install

```bash
git clone https://github.com/Aly-sher/Urdu-rag-framework.git && cd Urdu-rag-framework
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,tok,typology]"                    # light: tests, BM25, evaluation, typology. No torch.
pip install -e ".[ml]"                                  # add for dense retrieval, training, generation, data download
pytest -q
```

## Quickstart

### 1. Smoke test (works offline, light install)

```console
$ urdu-rag retrieve "پاکستان کا قومی کھیل کیا ہے؟" --corpus data/benchmark_pilot/corpus.jsonl -k 2
1. [p1_pos] score=5.139  پاکستان کا قومی کھیل ہاکی ہے۔
2. [p1_neg] score=2.066  کرکٹ پاکستان میں سب سے زیادہ دیکھا جانے والا کھیل ہے۔
```

### 2. Real benchmark evaluation

```console
# Validate the 619-query benchmark structure
$ urdu-rag validate-benchmark data/benchmark_v1
corpus=305 queries=619 dev=495 test=124 test_sha256=d4662f5f...
benchmark is valid

# Evaluate the BM25 baseline on the frozen test split
$ urdu-rag evaluate-retrieval --benchmark-dir data/benchmark_v1 --split test
queries evaluated: 124 (skipped, no relevant docs: 0)
metric        mean   95% bootstrap CI
MRR@10       0.809   [0.750, 0.864]
Recall@1     0.726   [0.645, 0.806]
nDCG@10      0.846   [0.797, 0.892]
...
```

The full report also lists Recall@3, Recall@5 and Recall@10. Use `--split dev` for tuning; evaluate the test split only for final numbers.

## Commands

| Command | What it does |
|---|---|
| `status` | Implemented / experimental / planned list |
| `normalize-text TEXT` | Show normalised and tokenised text |
| `fetch-data` | Random sample of Urdu Wikipedia, filtered and chunked into passages (needs `[ml]` and network) |
| `fetch-hf` | Seeded, bounded sample from a Hugging Face dataset, tagged with source id and licence |
| `clean` | Quality gate, language ID, exact dedup, PII scrub, normalise, chunk, near-dedup; writes passages, funnel, audit sample, manifest |
| `dedup`, `scrub-pii` | The deduplication and PII stages on their own |
| `decontaminate` | Drop passages sharing an n-gram with evaluation text (after normalisation) |
| `data-report` | Counts, length distribution, source and licence mix, cleaning funnel |
| `validate-licences`, `check-licences` | Validate `docs/licence_register.csv`; require a register row for every source |
| `validate-benchmark DIR` | Structural checks and frozen-test fingerprint |
| `retrieve QUERY` | Top-k passages; use `--method` with `bm25`, `dense` or `hybrid` |
| `evaluate-retrieval` | Metrics with bootstrap CIs for a benchmark and method, or for `--run-file` with `--qrels-file` |
| `evaluate-baseline` | BM25 versus an off-the-shelf dense model on the same queries with a paired bootstrap test (needs `[ml]`) |
| `mine-hard-negatives` | BM25 hard negatives from `--pairs-file` (query, positive, optional answer), excluding likely false negatives |
| `train-retriever` | InfoNCE bi-encoder training; refuses to run if any benchmark query is in the training data (needs `[ml]`) |
| `align-typology` | Rank anchor languages by typological distance to Urdu |
| `train-tokenizer` | BPE tokenizer training; reports fertility |
| `setup-lora`, `train-cpt` | LoRA and continual pre-training; `--init-strategy` takes `mean` or `random`, and `--smoke-test` runs 10 steps (experimental) |
| `check-groundedness` | Lexical proxy: lists answer words absent from the context |
| `generate` | Retrieve, then answer or abstain; `--no-llm` prints the prompt only |

`make fetch clean report licences` runs the data chain end to end (see the `Makefile`).

## Data pipeline

```
fetch-hf -> clean (quality -> language -> exact dedup -> PII -> normalise -> chunk -> near dedup) -> data-report -> check-licences
```

`urdu-rag clean` writes:

* `passages.jsonl`: cleaned, normalised, chunked passages with source, licence and document id
* `funnel.json`: documents in and out per stage, with reasons
* `removed_sample.jsonl`: a sample of removed items for a native-speaker audit
* `manifest.json`: input and output hashes, configuration and software version

Identical input and configuration give identical output.

What the pipeline can and cannot do:

* The language check is a function-word heuristic (Urdu versus Persian, Arabic, Shahmukhi Punjabi). It is a first filter; plug a trained
  model into the `LangID` protocol for production.
* Reversed PDF text is repaired when the letters are reversed (function-word evidence) and, separately, when the word order is reversed.
  Both are heuristics; every repair is counted in the funnel for audit.
* Near-duplicate removal uses MinHash with banded LSH and verifies every candidate with the exact Jaccard similarity, so it never removes
  a text that is not truly similar.
* PII scrubbing covers phone numbers, CNICs, emails and IBANs in ASCII, Arabic-Indic and Persian digits. It does **not** find names or
  street addresses. Review a sample by hand.
* Every source needs a row in `docs/licence_register.csv` before use. Rows are drafts until a person marks them verified.

## Benchmarks

A benchmark is a directory with four files:

| File | Fields |
|---|---|
| `corpus.jsonl` | `id`, `text` |
| `queries.jsonl` | `qid`, `query`, `split` (`dev` or `test`), `answerable`, `type` |
| `qrels.jsonl` | `qid`, `doc_id`, `rel` (graded relevance) |
| `meta.json` | name, version, language, licence, annotation notes, optional `test_sha256` |

Freeze the test split by recording the value of `benchmark_fingerprint` as `test_sha256` in `meta.json`. `validate-benchmark` then
fails if a test query or label changes. The validator also reports duplicate ids, unknown documents, answerable queries without labels, and
queries that appear in both splits.

| Benchmark | Queries | Corpus | Splits | Use |
|---|---|---|---|---|
| `data/benchmark_pilot/` | 5 | 10 passages | dev only | Structural smoke test. **Not evidence of anything.** |
| `data/benchmark_v1/` | 619 | 305 passages | 495 dev, 124 test (frozen) | Evaluation. Always use this for real numbers |

`benchmark_v1` is derived from LEGAL-UQA (see [Data sources](#data-sources-and-acknowledgements)). Its queries and relevance labels have
not been re-judged by pooling several retrievers, and it covers one domain.

## Tokenizer

`urdu-rag train-tokenizer` trains a byte-level BPE tokenizer on a passages corpus and reports **fertility** (tokens per whitespace word;
lower is better). The tokenizer trained for this project reached **1.14 tokens per word**. The command measures fertility on a sample of
the training corpus, so treat that number as an in-sample figure; a comparison against the base model's tokenizer on held-out text is on
the roadmap.

A new tokenizer means new token ids: pretrained embeddings do not transfer by index. `core/embedding_init.py` provides the `random` and
`mean` (subword-mean) initialisations used as baselines for the planned typology-informed method.

## Early observation: typology (not a result)

`urdu-rag align-typology` uses URIEL feature vectors through the `lang2vec` package, comparing only features observed for both languages
(about 45 to 48 percent of the 131 syntax and phonology features):

| Anchor | Mean abs. difference | Co-observed features |
|---|---|---|
| Punjabi (`pan`) | 0.048 | 62 |
| Hindi (`hin`) | 0.056 | 63 |
| Persian (`fas`) | 0.203 | 59 |
| English (`eng`) | 0.265 | 63 |
| Arabic (`ara`) | 0.463 | 58 |

Hindi and Punjabi are nearly tied, so "Hindi is the closest language" depends on which anchors are compared, and there is no significance
test. Arabic and Persian share Urdu's script yet are typologically far, which is why script and typology are kept separate. The
`lang2vec` package ships the original URIEL data; check whether you are using URIEL+ before naming it in a paper. Whether typological
distance predicts a useful embedding donor is an open experiment here, not a finding.

## Known limitations

* `benchmark_pilot` is a 5-query smoke test. For real evaluation, always use `benchmark_v1`.
* `benchmark_v1` is single-domain and small (305 passages), so absolute scores overstate how well the methods would do in open-domain search.
* On highly lexical domains such as legal and constitutional text, BM25 is a very strong baseline. Surpassing it with dense retrieval
  requires more training data (for example, synthetic question generation), which is an active roadmap item.
* The groundedness proxy is lexical: a verbatim copy scores 1.0 and valid paraphrases are flagged. Use its `unsupported` list, not the score.
* The stopword list is a seed list; have a native speaker review it. Negation (`نہیں`) is deliberately not a stopword.
* The tokenizer fertility figure is measured on the training sample (see [Tokenizer](#tokenizer)).
* `train-cpt`, `setup-lora`, `train-retriever`, dense retrieval with real models, generation with an LLM and the Wikipedia fetch need `[ml]`,
  model downloads and ideally a GPU. They are not exercised in CI.
* `lang2vec` pins `setuptools<81` (it imports `pkg_resources`) and installs a stray `lang2vec.py` into `bin/`; the code works around the latter.

## Roadmap

1. **Scale dense retrieval.** Generate synthetic question-passage pairs from the cleaned Wikipedia corpus (14k+ articles) to expand the
   training triplets, with a round-trip filter and a human audit sample, and compare against the BM25 baseline with a paired test.
2. **Hybrid retrieval.** Evaluate reciprocal rank fusion of BM25 and dense retrieval (the fusion is implemented; results are not yet reported).
3. **Broader benchmark.** Add distractor passages and further domains, pooled relevance judgements, and inter-annotator agreement.
4. **Grounding and faithfulness.** NLI-based faithfulness, citation precision, abstention accuracy.
5. **Track B.** WECHSEL-style, typology-informed initialisation against the `mean` and `random` baselines at real scale.

## Development

```bash
pip install -e ".[dev,tok,typology]"
pytest -q            # all tests; no GPU, no torch
ruff check .
```

* The light install runs the full test suite without torch; heavy dependencies are imported lazily.
* A regression test accompanies every defect fixed since the first prototype; see `CHANGELOG.md`.
* Contributions are welcome, especially from native Urdu speakers (stopword review, annotation, error analysis). Open an issue before large changes.

### Repository layout

```
src/urdu_rag/
  text/      normalize.py, tokenize.py
  core/      corpus, data_processor, benchmark, retrieval, evaluation, hard_negatives,
             typology, tokenization, embedding_init, model_setup, cpt_trainer, retrieval_trainer, generation
  data/      quality, langid, dedup, pii, pipeline, sources, report, licences
  configs/   schema.py          cli.py   status.py
configs/     YAML configurations for typology, tokenizer + LoRA, retriever training
data/        benchmark_pilot/, benchmark_v1/
docs/        licence_register.csv, DATASET_CARD_TEMPLATE.md
tests/       automated test suite
```

## Data sources and acknowledgements

* **LEGAL-UQA** (arXiv 2410.13013), a low-resource Urdu-English dataset for legal question answering: source of `benchmark_v1`. Check its
  licence and cite it when you use the benchmark.
* **Urdu Wikipedia**: CC BY-SA 4.0. Text derived from it is share-alike; the fetch command records this in each passage's `license` field.
* **FineWeb2** and **FinePDFs** (Urdu subsets): optional sources for the data pipeline, released under ODC-By 1.0 subject to Common Crawl terms.
* Every source used must have a verified row in `docs/licence_register.csv`.

## Citation

There is no paper yet. If you use this framework in your research, please cite the software using `CITATION.cff` (GitHub's
"Cite this repository" button reads it).

## License

MIT. See `LICENSE`.