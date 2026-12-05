"""urdu-rag command line interface. Heavy dependencies are imported inside the commands that need them,
so `urdu-rag --help`, `status`, retrieval with BM25 and evaluation work with the light core install."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import typer
import yaml

from urdu_rag.utils.logging import setup_logging

app = typer.Typer(help="Urdu RAG framework. Run `urdu-rag status` to see what is implemented.", no_args_is_help=True, add_completion=False)
logger = logging.getLogger("urdu_rag.cli")


@app.callback()
def _main(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    setup_logging(logging.DEBUG if verbose else logging.INFO)


def _yaml(path: Path) -> dict:
    if not path.exists():
        raise typer.BadParameter(f"config not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _fail(msg: str) -> None:
    typer.secho(f"error: {msg}", fg=typer.colors.RED, err=True)
    raise typer.Exit(1)


@app.command()
def status() -> None:
    """Show which components are implemented, experimental or planned."""
    from urdu_rag.status import COMPONENTS

    for name, st, where in COMPONENTS:
        typer.echo(f"{st:<30} {name}  [{where}]")


@app.command("normalize-text")
def normalize_text(text: str) -> None:
    """Print the normalised and tokenised form of TEXT."""
    from urdu_rag.text.normalize import normalize
    from urdu_rag.text.tokenize import tokenize

    typer.echo(normalize(text))
    typer.echo(" | ".join(tokenize(text)))


@app.command("fetch-data")
def fetch_data(samples: int = typer.Option(500, help="Number of ARTICLES to sample (each becomes several passages)"),
               out: Path = Path("data/urdu_passages.jsonl"), seed: int = 0, max_chars: int = 500) -> None:
    """Download a random sample of Urdu Wikipedia, filter and chunk into passages (needs `urdu-rag[ml]` and network)."""
    from urdu_rag.core.corpus import fetch_wikipedia_passages

    n = fetch_wikipedia_passages(out, samples, seed, max_chars)
    typer.echo(f"wrote {n} passages to {out}")


@app.command()
def decontaminate(corpus: Path = typer.Option(..., help="Passages JSONL to clean"),
                  reference: Path = typer.Option(..., help="Benchmark directory or JSONL with 'text' fields to decontaminate against"),
                  out: Path = Path("data/urdu_passages.clean.jsonl"), ngram: int = 8) -> None:
    """Remove passages that share an n-gram with evaluation text (after Urdu normalisation)."""
    from urdu_rag.core.benchmark import load_benchmark
    from urdu_rag.core.corpus import read_jsonl, write_jsonl
    from urdu_rag.core.data_processor import UrduDataProcessor

    rows = list(read_jsonl(corpus))
    ref_texts = load_benchmark(reference).corpus_texts if reference.is_dir() else [r["text"] for r in read_jsonl(reference)]
    clean, removed = UrduDataProcessor().decontaminate_with_report([r["text"] for r in rows], ref_texts, ngram)
    removed_set = set(removed)
    write_jsonl(out, [r for i, r in enumerate(rows) if i not in removed_set])
    typer.echo(f"kept {len(rows) - len(removed)}/{len(rows)} passages ({len(removed)} removed) -> {out}")


@app.command("validate-benchmark")
def validate_benchmark_cmd(benchmark_dir: Path) -> None:
    """Check a benchmark directory for structural problems and a modified frozen test split."""
    from urdu_rag.core.benchmark import benchmark_fingerprint, load_benchmark, validate_benchmark

    b = load_benchmark(benchmark_dir)
    problems = validate_benchmark(b)
    n = {s: len(b.split(s)) for s in ("dev", "test")}
    typer.echo(f"corpus={len(b.corpus_ids)} queries={len(b.queries)} dev={n['dev']} test={n['test']} test_sha256={benchmark_fingerprint(b)[:16]}...")
    if problems:
        for p in problems:
            typer.secho(f"  problem: {p}", fg=typer.colors.RED)
        raise typer.Exit(1)
    typer.echo("benchmark is valid")


def _run_system(b, queries: list[dict], method: str, model: str, cache_dir: Optional[Path], depth: int = 100) -> dict[str, list[str]]:
    from urdu_rag.core.retrieval import build_retriever

    retr = build_retriever(method, b.corpus_ids, b.corpus_texts, model, cache_dir)
    return {q["qid"]: [d for d, _ in retr.search(q["query"], depth)] for q in queries}


def _select_queries(b, split: str) -> list[dict]:
    qs = b.answerable(b.split(split))
    if not qs:
        _fail(f"split '{split}' has no answerable queries in this benchmark")
    return qs


@app.command()
def retrieve(query: str, corpus: Path = typer.Option(..., help="Passages JSONL"), method: str = "bm25",
             k: int = typer.Option(5, "--k", "-k", help="Number of passages"),
             model: str = "BAAI/bge-m3", cache_dir: Optional[Path] = None) -> None:
    """Retrieve the top-k passages for QUERY."""
    from urdu_rag.core.corpus import load_passages
    from urdu_rag.core.retrieval import build_retriever

    ids, texts = load_passages(corpus)
    lookup = dict(zip(ids, texts))
    for rank, (d, s) in enumerate(build_retriever(method, ids, texts, model, cache_dir).search(query, k), 1):
        typer.echo(f"{rank}. [{d}] score={s:.3f}  {lookup[d][:120]}")


@app.command("evaluate-retrieval")
def evaluate_retrieval(benchmark_dir: Optional[Path] = None, method: str = "bm25", split: str = "dev",
                       model: str = "BAAI/bge-m3", cache_dir: Optional[Path] = None,
                       run_file: Optional[Path] = typer.Option(None, help="JSON {qid: [doc_ids]} to evaluate instead of running a system"),
                       qrels_file: Optional[Path] = typer.Option(None, help="JSON {qid: {doc_id: rel}} (with --run-file)"),
                       out_run: Optional[Path] = None) -> None:
    """Evaluate a retriever (or a saved run) with Recall@k, MRR@10 and nDCG@10 plus bootstrap confidence intervals."""
    from urdu_rag.core.benchmark import load_benchmark, validate_benchmark
    from urdu_rag.core.evaluation import evaluate_run, format_report

    if run_file or qrels_file:
        if not (run_file and qrels_file):
            _fail("--run-file and --qrels-file must be given together")
        run = json.loads(run_file.read_text(encoding="utf-8"))
        qrels = json.loads(qrels_file.read_text(encoding="utf-8"))
    else:
        if benchmark_dir is None:
            _fail("give --benchmark-dir, or --run-file with --qrels-file")
        b = load_benchmark(benchmark_dir)
        problems = validate_benchmark(b)
        if problems:
            _fail("benchmark invalid: " + "; ".join(problems[:3]))
        qs = _select_queries(b, split)
        run = _run_system(b, qs, method, model, cache_dir)
        qrels = {q["qid"]: b.qrels[q["qid"]] for q in qs}
        if out_run:
            out_run.write_text(json.dumps(run, ensure_ascii=False), encoding="utf-8")
    typer.echo(format_report(evaluate_run(run, qrels)))


@app.command("evaluate-baseline")
def evaluate_baseline(benchmark_dir: Path, split: str = "dev", model: str = "BAAI/bge-m3", cache_dir: Optional[Path] = None) -> None:
    """Compare BM25 and an off-the-shelf dense model on the SAME queries, with a paired bootstrap test (needs urdu-rag[ml])."""
    from urdu_rag.core.benchmark import load_benchmark, validate_benchmark
    from urdu_rag.core.evaluation import evaluate_run, format_report, paired_bootstrap

    b = load_benchmark(benchmark_dir)
    problems = validate_benchmark(b)
    if problems:
        _fail("benchmark invalid: " + "; ".join(problems[:3]))
    qs = _select_queries(b, split)
    qrels = {q["qid"]: b.qrels[q["qid"]] for q in qs}
    results = {m: evaluate_run(_run_system(b, qs, m, model, cache_dir), qrels) for m in ("bm25", "dense")}
    for m, r in results.items():
        typer.echo(f"\n== {m} ==\n{format_report(r)}")
    qids = sorted(qrels)
    for metric in ("MRR@10", "nDCG@10"):
        t = paired_bootstrap(results["dense"].values(metric, qids), results["bm25"].values(metric, qids))
        typer.echo(f"\ndense - bm25 on {metric}: diff={t['mean_diff']:+.3f} CI=[{t['ci_low']:+.3f}, {t['ci_high']:+.3f}] p={t['p_value']:.3f}")


@app.command("mine-hard-negatives")
def mine_hard_negatives(corpus: Path = typer.Option(..., help="Passages JSONL"),
                        pairs_file: Path = typer.Option(..., help="JSONL with query, positive and optional answer"),
                        out: Path = Path("data/training_triplets.jsonl"), k_negatives: int = 3, skip_top: int = 0, pool: int = 50) -> None:
    """Mine BM25 hard negatives for each (query, positive) pair, excluding likely false negatives."""
    from urdu_rag.core.corpus import load_passages, read_jsonl, write_jsonl
    from urdu_rag.core.hard_negatives import BM25HardNegativeMiner

    ids, texts = load_passages(corpus)
    pairs = list(read_jsonl(pairs_file))
    miner = BM25HardNegativeMiner(texts, ids)
    trips = miner.mine_triplets([p["query"] for p in pairs], [p["positive"] for p in pairs], k_negatives, skip_top, pool,
                                answers=[p.get("answer") for p in pairs])
    write_jsonl(out, [{"query": q, "positive": p, "negative": n} for q, p, n in trips])
    typer.echo(f"wrote {len(trips)} triplets to {out}; filtered candidates: {dict(miner.stats)}")


@app.command("train-retriever")
def train_retriever(train_file: Path = typer.Option(..., help="Triplets JSONL (query, positive, negative)"),
                    config: Path = Path("configs/phase3_retrieval.yaml"),
                    benchmark_dir: Optional[Path] = typer.Option(None, help="If given, refuse to train on any of its queries")) -> None:
    """Fine-tune the bi-encoder with InfoNCE. Needs urdu-rag[ml]."""
    from urdu_rag.configs.schema import RetrievalConfig
    from urdu_rag.core.benchmark import load_benchmark
    from urdu_rag.core.retrieval_trainer import BiEncoderTrainer

    eval_q = [q["query"] for q in load_benchmark(benchmark_dir).queries] if benchmark_dir else None
    out = BiEncoderTrainer(RetrievalConfig(**_yaml(config)["retrieval"])).train(train_file, eval_q)
    typer.echo(f"saved bi-encoder to {out}")


@app.command("align-typology")
def align_typology(config: Path = Path("configs/phase1_typology.yaml"), out: Path = Path("runs/typology_distances.json")) -> None:
    """Rank anchor languages by typological distance to the target, using features observed in both languages."""
    from urdu_rag.configs.schema import TypologyConfig
    from urdu_rag.core.typology import TypologicalAligner

    cfg = TypologyConfig(**_yaml(config)["typology"])
    res = TypologicalAligner(cfg.target_lang, cfg.anchor_langs, min_overlap=cfg.min_overlap).compute_distances()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([r.__dict__ for r in res], indent=2), encoding="utf-8")
    for r in res:
        typer.echo(f"{cfg.target_lang}-{r.anchor}: mean|diff|={r.mean_abs_diff:.3f} over {r.n_features} co-observed features ({r.coverage:.0%} coverage)")
    typer.echo("Note: this ranks languages by typological similarity only; whether it predicts a useful embedding donor is untested.")


@app.command("train-tokenizer")
def train_tokenizer(config: Path = Path("configs/phase2_tokenizer_lora.yaml")) -> None:
    """Train a BPE tokenizer on the passages corpus and report fertility (tokens per word)."""
    from urdu_rag.configs.schema import TokenizerConfig
    from urdu_rag.core.corpus import read_jsonl
    from urdu_rag.core.tokenization import fertility, train_bpe

    cfg = TokenizerConfig(**_yaml(config)["tokenizer"])
    texts = [r["text"] for r in read_jsonl(cfg.corpus_path)]
    cfg.text_dump_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.text_dump_path.write_text("\n".join(texts), encoding="utf-8")
    tok = train_bpe([cfg.text_dump_path], cfg.vocab_size, cfg.byte_level)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    tok.save(str(cfg.output_dir / "tokenizer.json"))
    typer.echo(f"saved tokenizer (vocab={tok.get_vocab_size()}) fertility={fertility(lambda t: tok.encode(t).tokens, texts[:1000]):.2f} tokens/word")
    typer.echo("To use it with transformers, wrap it with PreTrainedTokenizerFast(tokenizer_file=...) and save_pretrained into the tokenizer dir.")


@app.command("setup-lora")
def setup_lora(config: Path = Path("configs/phase2_tokenizer_lora.yaml"), init_strategy: str = "mean") -> None:
    """Load the base model, attach LoRA (and swap in the new tokenizer if present). Needs urdu-rag[ml]."""
    from transformers import AutoTokenizer

    from urdu_rag.configs.schema import CPTConfig, LoRAConfig
    from urdu_rag.core.model_setup import LoRAModelInitializer

    raw = _yaml(config)
    tok_dir = Path(CPTConfig(**raw.get("cpt", {})).tokenizer_dir)
    tok = AutoTokenizer.from_pretrained(str(tok_dir)) if (tok_dir / "tokenizer_config.json").exists() else None
    _, trainable, total = LoRAModelInitializer(LoRAConfig(**raw["lora"])).initialize(tok, init_strategy)
    typer.echo(f"trainable {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")


@app.command("train-cpt")
def train_cpt(config: Path = Path("configs/phase2_tokenizer_lora.yaml"), data_file: Path = Path("data/urdu_passages.jsonl"),
              init_strategy: str = typer.Option("mean", help="mean (subword-mean) or random. 'wechsel' is not implemented."),
              smoke_test: bool = typer.Option(False, help="Run only 10 steps to check the plumbing")) -> None:
    """Continual pre-training (experimental). Run once per --init-strategy to compare initialisations on eval loss."""
    from urdu_rag.configs.schema import CPTConfig, LoRAConfig
    from urdu_rag.core.cpt_trainer import CPTTrainer

    raw = _yaml(config)
    report = CPTTrainer(LoRAConfig(**raw["lora"]), CPTConfig(**raw["cpt"])).train(data_file, init_strategy, smoke_test)
    typer.echo(json.dumps(report, indent=2))


@app.command("check-groundedness")
def check_groundedness(answer: str, context: str) -> None:
    """Lexical groundedness PROXY (not faithfulness): lists answer words that do not appear in the context."""
    from urdu_rag.core.evaluation import LexicalGroundednessProxy

    r = LexicalGroundednessProxy().analyze(answer, context)
    typer.echo(f"score={r.score:.2f} fully_supported={r.fully_supported} unsupported={list(r.unsupported)}")
    typer.echo("Limits: a verbatim copy scores 1.0 and paraphrases are penalised; validate against NLI and human labels.")


@app.command()
def generate(query: str, corpus: Path = typer.Option(..., help="Passages JSONL"), method: str = "bm25",
             k: int = typer.Option(3, "--k", "-k", help="Number of passages"),
             model: str = typer.Option("Qwen/Qwen2.5-0.5B-Instruct", help="Causal LM name or merged model directory"),
             retriever_model: str = "BAAI/bge-m3", min_score: float = typer.Option(0.0, help="Abstain if the best retrieval score is below this"),
             no_llm: bool = typer.Option(False, help="Only retrieve and print the prompt")) -> None:
    """Retrieve passages, then answer from them (or abstain)."""
    from urdu_rag.core.corpus import load_passages
    from urdu_rag.core.generation import Context, build_prompt, should_abstain
    from urdu_rag.core.retrieval import build_retriever

    ids, texts = load_passages(corpus)
    lookup = dict(zip(ids, texts))
    hits = build_retriever(method, ids, texts, retriever_model).search(query, k)
    ctx = [Context(d, lookup[d], s) for d, s in hits]
    if no_llm:
        typer.echo(build_prompt(query, ctx))
        typer.echo(f"\nwould abstain: {should_abstain(ctx, min_score)}")
        return
    from urdu_rag.core.generation import UrduRAGGenerator

    res = UrduRAGGenerator(model).answer(query, ctx, min_score)
    typer.echo(res["answer"])
    if res["invalid_citations"]:
        typer.secho(f"warning: answer cites passages that were not provided: {res['invalid_citations']}", fg=typer.colors.YELLOW)



# ---------------------------------------------------------------- data pipeline (roadmap stages 1 to 9)

@app.command("fetch-hf")
def fetch_hf(dataset: str = typer.Option(..., help="e.g. HuggingFaceFW/fineweb-2"), out: Path = typer.Option(..., help="Output documents JSONL"),
             config: Optional[str] = typer.Option(None, help="e.g. urd_Arab"), samples: int = 10000, seed: int = 0,
             source_id: str = typer.Option("hf_dataset", help="Must match a row in the licence register"),
             license_text: str = typer.Option("see licence register", "--license"), text_field: str = "text",
             id_field: str = "id", url_field: str = "url", split: str = "train") -> None:
    """Stream a bounded, seeded sample of documents from a Hugging Face dataset (needs `urdu-rag[ml]` and network)."""
    from urdu_rag.data.sources import fetch_hf_documents

    n = fetch_hf_documents(out, dataset, config, samples, seed, text_field, id_field, url_field, source_id, license_text, split)
    typer.echo(f"wrote {n} documents to {out}")


@app.command()
def clean(in_path: Path = typer.Option(..., "--in", help="Documents JSONL (id, text, source, license)"),
          out_dir: Path = typer.Option(Path("data/clean"), "--out-dir"), max_chars: int = 500, near_dup_threshold: float = 0.8,
          keep_unknown_language: bool = False, no_chunk: bool = False, no_pii: bool = False) -> None:
    """Quality gate, language ID, exact dedup, PII scrub, normalise, chunk, near-dedup. Writes passages, funnel, audit sample, manifest."""
    from urdu_rag.data.pipeline import CleanConfig, clean_file

    cfg = CleanConfig(max_chars=max_chars, near_dup_threshold=near_dup_threshold, keep_unknown_language=keep_unknown_language,
                      chunk=not no_chunk, scrub_pii=not no_pii)
    m = clean_file(in_path, out_dir, cfg)
    typer.echo(f"{m['n_documents_in']} documents -> {m['n_passages_out']} passages; wrote {out_dir}/ (passages, funnel, removed_sample, manifest)")


@app.command()
def dedup(in_path: Path = typer.Option(..., "--in", help="Passages JSONL"), out: Path = typer.Option(..., help="Output JSONL"),
          threshold: float = 0.8, exact_only: bool = False) -> None:
    """Remove exact and (unless --exact-only) near-duplicate passages, keeping the first occurrence."""
    from urdu_rag.core.corpus import read_jsonl, write_jsonl
    from urdu_rag.data.dedup import dedup_exact, near_duplicates

    rows = list(read_jsonl(in_path))
    keep, dropped_exact = dedup_exact([r["text"] for r in rows])
    rows = [rows[i] for i in keep]
    dropped_near: list[int] = [] if exact_only else near_duplicates([r["text"] for r in rows], threshold)
    drop = set(dropped_near)
    write_jsonl(out, [r for i, r in enumerate(rows) if i not in drop])
    typer.echo(f"removed {len(dropped_exact)} exact and {len(dropped_near)} near duplicates; kept {len(rows) - len(drop)} -> {out}")


@app.command("scrub-pii")
def scrub_pii_cmd(in_path: Path = typer.Option(..., "--in", help="JSONL with a 'text' field"), out: Path = typer.Option(..., help="Output JSONL")) -> None:
    """Replace phone numbers, CNICs, emails and IBANs with placeholders. Review a sample by hand: names and addresses are NOT handled."""
    from collections import Counter

    from urdu_rag.core.corpus import read_jsonl, write_jsonl
    from urdu_rag.data.pii import scrub

    total: Counter = Counter()
    rows = []
    for r in read_jsonl(in_path):
        r["text"], c = scrub(r["text"])
        total.update(c)
        rows.append(r)
    write_jsonl(out, rows)
    typer.echo(f"replacements: {dict(total)} -> {out}")


@app.command("data-report")
def data_report_cmd(passages: Path = typer.Option(..., help="Passages JSONL"), funnel: Optional[Path] = typer.Option(None, help="funnel.json"),
                    out_md: Optional[Path] = None) -> None:
    """Counts, length distribution, source and licence mix, cleaning funnel."""
    from urdu_rag.data.report import data_report, format_markdown

    md = format_markdown(data_report(passages, funnel))
    if out_md:
        out_md.write_text(md, encoding="utf-8")
    typer.echo(md)


@app.command("validate-licences")
def validate_licences(register: Path = Path("docs/licence_register.csv")) -> None:
    """Check the licence register for missing columns, duplicates and invalid values."""
    from urdu_rag.data.licences import validate_register

    problems = validate_register(register)
    for p in problems:
        typer.secho(f"  problem: {p}", fg=typer.colors.RED)
    if problems:
        raise typer.Exit(1)
    typer.echo("licence register is valid")


@app.command("check-licences")
def check_licences(passages: Path = typer.Option(..., help="Passages JSONL"), register: Path = Path("docs/licence_register.csv"),
                   strict: bool = typer.Option(False, help="Also fail unless every source is redistributable AND its licence was verified by a person")) -> None:
    """Every source in the passages must have a row in the register. Reports what may be published."""
    from urdu_rag.data.licences import check_passages

    r = check_passages(passages, register)
    typer.echo(f"passages per source: {r['passages_per_source']}")
    if r["unregistered"]:
        typer.secho(f"UNREGISTERED sources (add a register row first): {r['unregistered']}", fg=typer.colors.RED)
    if r["not_redistributable_or_unknown"]:
        typer.secho(f"not redistributable or unknown: {r['not_redistributable_or_unknown']} (publish IDs and a script, not the text)", fg=typer.colors.YELLOW)
    if r["unverified"]:
        typer.secho(f"licence not yet verified by a person: {r['unverified']}", fg=typer.colors.YELLOW)
    if r["unregistered"] or (strict and not r["ok_to_publish"]):
        raise typer.Exit(1)

if __name__ == "__main__":
    app()