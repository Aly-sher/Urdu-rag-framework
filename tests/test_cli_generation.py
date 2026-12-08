import json
import sys

import pytest
from typer.testing import CliRunner

from urdu_rag.cli import app
from urdu_rag.core.corpus import read_jsonl, write_jsonl
from urdu_rag.core.generation import ABSTAIN_MESSAGE, Context, build_prompt, extract_citations, invalid_citations, should_abstain

runner = CliRunner()
PILOT = "data/benchmark_pilot"


def _passages(tmp_path):
    p = tmp_path / "passages.jsonl"
    write_jsonl(p, [{"id": "cap", "text": "اسلام آباد پاکستان کا دارالحکومت ہے۔"}, {"id": "khi", "text": "کراچی پاکستان کا سب سے بڑا شہر ہے۔"},
                    {"id": "hky", "text": "ہاکی پاکستان کا قومی کھیل ہے۔"}, {"id": "ind", "text": "دریائے سندھ پاکستان کا سب سے لمبا دریا ہے۔"}])
    return p


# ---------------------------------------------------------------- import hygiene
def test_light_modules_import_without_torch():
    """Verify that importing core modules does not trigger a torch import at module level.
    
    Note: This test checks that the modules themselves don't import torch at the top level.
    If torch is already loaded from a previous test, we skip this check.
    """
    had_torch = "torch" in sys.modules
    import urdu_rag.core.cpt_trainer  # noqa: F401
    import urdu_rag.core.generation  # noqa: F401
    import urdu_rag.core.model_setup  # noqa: F401
    import urdu_rag.core.retrieval_trainer  # noqa: F401
    if not had_torch:
        assert "torch" not in sys.modules, "torch was imported at module level by one of the core modules"


def test_lora_initializer_has_the_method_the_cli_calls_regression():
    from urdu_rag.core.model_setup import LoRAModelInitializer
    assert hasattr(LoRAModelInitializer, "initialize") and not hasattr(LoRAModelInitializer, "setup")
    assert "initialize(" in open("src/urdu_rag/cli.py", encoding="utf-8").read()


# ---------------------------------------------------------------- CLI
def test_help_and_status():
    out = runner.invoke(app, ["--help"])
    assert out.exit_code == 0 and "evaluate-retrieval" in out.output and "generate" in out.output
    st = runner.invoke(app, ["status"])
    assert st.exit_code == 0 and "planned" in st.output and "WECHSEL" in st.output and "implemented+tested" in st.output


def test_normalize_text_command():
    r = runner.invoke(app, ["normalize-text", "كتاب ٢٠٢٦؟"])
    assert r.exit_code == 0 and "کتاب 2026؟" in r.output


def test_fetch_data_is_wired_to_the_real_signature_regression(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr("urdu_rag.core.corpus.fetch_wikipedia_passages", lambda out, n, seed, mc: seen.update(out=out, n=n, seed=seed) or 7)
    r = runner.invoke(app, ["fetch-data", "--samples", "12", "--seed", "3", "--out", str(tmp_path / "o.jsonl")])
    assert r.exit_code == 0 and seen["n"] == 12 and seen["seed"] == 3 and "wrote 7" in r.output       # original crashed with TypeError


def test_evaluate_retrieval_on_pilot_benchmark():
    r = runner.invoke(app, ["evaluate-retrieval", "--benchmark-dir", PILOT])
    assert r.exit_code == 0 and "queries evaluated: 5" in r.output and "MRR@10" in r.output and "nDCG@10" in r.output
    assert "smoke test" in r.output                                           # honest warning for n < 30


def test_evaluate_retrieval_respects_its_arguments_regression(tmp_path):
    qrels, good, bad = tmp_path / "q.json", tmp_path / "good.json", tmp_path / "bad.json"
    qrels.write_text(json.dumps({"q1": {"a": 1}, "q2": {"b": 1}}))
    good.write_text(json.dumps({"q1": ["a"], "q2": ["b"]}))
    bad.write_text(json.dumps({"q1": ["z"], "q2": ["z"]}))
    g = runner.invoke(app, ["evaluate-retrieval", "--run-file", str(good), "--qrels-file", str(qrels)])
    b = runner.invoke(app, ["evaluate-retrieval", "--run-file", str(bad), "--qrels-file", str(qrels)])
    assert "MRR@10       1.000" in g.output and "MRR@10       0.000" in b.output     # the original ignored both files
    assert runner.invoke(app, ["evaluate-retrieval", "--run-file", str(good)]).exit_code == 1
    assert runner.invoke(app, ["evaluate-retrieval"]).exit_code == 1


def test_missing_split_fails_cleanly():
    r = runner.invoke(app, ["evaluate-retrieval", "--benchmark-dir", PILOT, "--split", "test"])
    assert r.exit_code == 1 and "no answerable queries" in r.output


def test_validate_benchmark_command():
    r = runner.invoke(app, ["validate-benchmark", PILOT])
    assert r.exit_code == 0 and "benchmark is valid" in r.output


def test_retrieve_command(tmp_path):
    r = runner.invoke(app, ["retrieve", "پاکستان کا دارالحکومت کون سا شہر ہے؟", "--corpus", str(_passages(tmp_path)), "-k", "2"])
    assert r.exit_code == 0 and "[cap]" in r.output.splitlines()[0]


def test_mine_hard_negatives_uses_the_given_queries_regression(tmp_path):
    pairs = tmp_path / "pairs.jsonl"
    write_jsonl(pairs, [{"query": "پاکستان کا قومی کھیل کیا ہے؟", "positive": "ہاکی پاکستان کا قومی کھیل ہے۔"},
                        {"query": "پاکستان کا سب سے بڑا شہر کون سا ہے؟", "positive": "کراچی پاکستان کا سب سے بڑا شہر ہے۔"},
                        {"query": "سندھ دریا کی لمبائی کیا ہے؟", "positive": "دریائے سندھ پاکستان کا سب سے لمبا دریا ہے۔"}])
    out = tmp_path / "t.jsonl"
    r = runner.invoke(app, ["mine-hard-negatives", "--corpus", str(_passages(tmp_path)), "--pairs-file", str(pairs), "--out", str(out), "--k-negatives", "2"])
    rows = list(read_jsonl(out))
    assert r.exit_code == 0 and len(rows) == 6 and {x["query"] for x in rows} == {p["query"] for p in read_jsonl(pairs)}
    assert all(x["negative"] != x["positive"] for x in rows)                 # original hard-coded two queries and ignored --queries-file


def test_decontaminate_command(tmp_path):
    corpus = tmp_path / "c.jsonl"
    leak = "علامہ اقبال نو نومبر اٹھارہ سو ستتر کو سیالکوٹ میں پیدا ہوئے تھے اور بعد میں لاہور منتقل ہوئے"
    write_jsonl(corpus, [{"id": "1", "text": leak}, {"id": "2", "text": "ہاکی پاکستان کا قومی کھیل ہے اور بہت مقبول بھی ہے"}])
    ref = tmp_path / "ref.jsonl"
    write_jsonl(ref, [{"text": "علامہ اقبال نو نومبر اٹھارہ سو ستتر کو سیالکوٹ میں پیدا ہوئے تھے"}])
    out = tmp_path / "clean.jsonl"
    r = runner.invoke(app, ["decontaminate", "--corpus", str(corpus), "--reference", str(ref), "--out", str(out)])
    assert r.exit_code == 0 and [x["id"] for x in read_jsonl(out)] == ["2"] and "1 removed" in r.output


def test_check_groundedness_command_lists_unsupported_words():
    r = runner.invoke(app, ["check-groundedness", "علامہ اقبال لاہور میں پیدا ہوئے۔", "علامہ اقبال سیالکوٹ میں پیدا ہوئے۔"])
    assert r.exit_code == 0 and "fully_supported=False" in r.output and "لاہور" in r.output


def test_train_retriever_refuses_leaked_eval_queries(tmp_path):
    trip = tmp_path / "t.jsonl"
    write_jsonl(trip, [{"query": "پاکستان کا قومی کھیل کیا ہے؟", "positive": "ہاکی", "negative": "کرکٹ"}])   # an eval query from the pilot
    r = runner.invoke(app, ["train-retriever", "--train-file", str(trip), "--benchmark-dir", PILOT])
    assert r.exit_code != 0 and "leakage" in str(r.exception)


def test_align_typology_command(tmp_path):
    try:
        import lang2vec.lang2vec  # noqa: F401
    except (ImportError, FileNotFoundError):
        pytest.skip("lang2vec data files missing on this environment")
    r = runner.invoke(app, ["align-typology", "--out", str(tmp_path / "d.json")])
    assert r.exit_code == 0 and "urd-hin" in r.output and (tmp_path / "d.json").exists()


def test_generate_without_llm_prints_numbered_prompt_and_abstention_flag(tmp_path):
    r = runner.invoke(app, ["generate", "پاکستان کا دارالحکومت کون سا شہر ہے؟", "--corpus", str(_passages(tmp_path)), "--no-llm", "-k", "2"])
    assert r.exit_code == 0 and "[1]" in r.output and "سوال" in r.output and "would abstain: False" in r.output


# ---------------------------------------------------------------- generation helpers
def test_prompt_abstention_and_citation_checks():
    ctx = [Context("a", "متن ایک", 3.0), Context("b", "متن دو", 1.0)]
    p = build_prompt("سوال؟", ctx)
    assert "[1] متن ایک" in p and "[2] متن دو" in p and "سوال؟" in p
    assert should_abstain([], 0.0) and should_abstain(ctx, 5.0) and not should_abstain(ctx, 2.0)
    assert extract_citations("جواب [2] اور [1] پھر [2]") == [1, 2]
    assert invalid_citations("جواب [1] [3]", 2) == [3]
    assert ABSTAIN_MESSAGE
