import json
import shutil

from urdu_rag.core.benchmark import Benchmark, benchmark_fingerprint, load_benchmark, validate_benchmark

PILOT = "data/benchmark_pilot"


def test_pilot_benchmark_loads_and_validates():
    b = load_benchmark(PILOT)
    assert len(b.queries) == 5 and len(b.corpus_ids) == 10
    assert validate_benchmark(b) == []
    assert b.qrels["q4"] == {"p4_pos": 2, "p4_neg": 1}          # graded: the original 'negative' is partially relevant


def _tiny(**over):
    base = dict(corpus_ids=["d1", "d2"], corpus_texts=["الف", "ب"],
                queries=[{"qid": "q1", "query": "سوال ایک", "split": "dev", "answerable": True},
                         {"qid": "q2", "query": "سوال دو", "split": "test", "answerable": True},
                         {"qid": "q3", "query": "سوال تین", "split": "test", "answerable": False}],
                qrels={"q1": {"d1": 1}, "q2": {"d2": 1}}, meta={})
    base.update(over)
    return Benchmark(**base)


def test_validator_catches_structural_problems():
    assert validate_benchmark(_tiny()) == []
    assert any("no qrels" in p for p in validate_benchmark(_tiny(qrels={"q1": {"d1": 1}})))
    assert any("unknown doc" in p for p in validate_benchmark(_tiny(qrels={"q1": {"zzz": 1}, "q2": {"d2": 1}})))
    assert any("marked unanswerable" in p for p in validate_benchmark(_tiny(qrels={"q1": {"d1": 1}, "q2": {"d2": 1}, "q3": {"d1": 1}})))
    assert any("duplicate corpus ids" in p for p in validate_benchmark(_tiny(corpus_ids=["d1", "d1"])))


def test_query_in_both_splits_is_flagged():
    qs = [{"qid": "a", "query": "پاکستان کا قومی کھیل؟", "split": "dev", "answerable": True},
          {"qid": "b", "query": "پاکستان کا قومی کھیل", "split": "test", "answerable": True}]
    problems = validate_benchmark(_tiny(queries=qs, qrels={"a": {"d1": 1}, "b": {"d1": 1}}))
    assert any("both dev and test" in p for p in problems)


def test_frozen_test_fingerprint_detects_edits():
    b = _tiny()
    b.meta["test_sha256"] = benchmark_fingerprint(b)
    assert validate_benchmark(b) == []
    b.qrels["q2"] = {"d1": 1}                                    # silently change a test label
    assert any("fingerprint" in p for p in validate_benchmark(b))


def test_answerable_helper_excludes_unanswerable():
    b = _tiny()
    assert [q["qid"] for q in b.answerable(b.split("test"))] == ["q2"]


def test_load_benchmark_from_copy(tmp_path):
    shutil.copytree(PILOT, tmp_path / "b")
    (tmp_path / "b" / "meta.json").write_text(json.dumps({"name": "x"}), encoding="utf-8")
    assert load_benchmark(tmp_path / "b").meta["name"] == "x"