---
language: [ur]
license: other            # replace: use a single licence if all records share one; otherwise 'other' plus the table below
task_categories: [text-retrieval, question-answering]
tags: [urdu, retrieval, rag, low-resource]
pretty_name: "<dataset name>"
---

# <Dataset name>

One sentence: what this is and who it is for.

## Dataset summary
Number of passages, documents, queries, languages and scripts; version; date.

## Intended use
What it is for (retrieval evaluation, training a retriever, ...). **Out of scope:** medical, legal or financial decisions; training on the test split.

## Sources and licences
| Source | Licence | Redistribution | Records | Notes |
|---|---|---|---|---|

Every record carries `source` and `license` fields. Text from share-alike sources stays share-alike.

## How it was built
Pipeline version, config hash, stages and counts (paste `funnel.json`), language-ID method, deduplication thresholds, PII handling and what it does not cover.

## Quality audit
Sample size, annotators, share usable / partly usable / unusable, main defect types.

## Splits and contamination
How splits were made (by document), test fingerprint (sha256), canary string, decontamination sources.
**Please do not train on the test split.**

## Annotation (benchmarks only)
Guidelines link, annotator background (anonymised), compensation or credit, agreement statistics, adjudication.

## Biases and limitations
Dialect, register, topic, region and domain coverage; what is known to be missing.

## Personal data and takedown
What was removed, how to report a problem, contact address, takedown process.

## Citation
BibTeX or link to `CITATION.cff`.

canary GUID: <generate once and put it in every benchmark file>