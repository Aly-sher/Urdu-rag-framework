import math

import numpy as np
import pytest

from urdu_rag.core.benchmark import load_benchmark
from urdu_rag.core.evaluation import (
    LexicalGroundednessProxy,
    RetrievalEvaluator,
    bootstrap_ci,
    evaluate_run,
    format_report,
    ndcg_at_k,
    paired_bootstrap,
    recall_at_k,
    reciprocal_rank,
)
from urdu_rag.core.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, reciprocal_rank_fusion


# ------------------------------------------------------------------ metrics
def test_basic_metrics_hand_computed():
    rel = {"a": 1, "b": 1}
    assert recall_at_k(["x", "a", "y", "b"], rel, 2) == 0.5
    assert recall_at_k(["x", "a", "y", "b"], rel, 4) == 1.0
    assert reciprocal_rank(["x", "y", "b"], rel) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x", "y", "b"], rel, cutoff=2) == 0.0
    assert recall_at_k(["a"], {}, 1) == 0.0


def test_ndcg_graded_hand_computed():
    rel = {"a": 2, "b": 1}
    dcg = 1 / math.log2(2) + 3 / math.log2(3)          # ranking [b, a]
    idcg = 3 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(["b", "a"], rel, 10) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(["a", "b"], rel, 10) == pytest.approx(1.0)


def test_ndcg_ideal_uses_all_judged_documents():
    assert ndcg_at_k(["a"], {"a": 1, "b": 1, "c": 1}, 1) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "a"], {"a": 1, "b": 1, "c": 1}, 2) < 1.0


def test_evaluate_run_handles_missing_and_unanswerable_queries():
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}, "q3": {}}
    res = evaluate_run({"q1": ["a"]}, qrels)                      # q2 missing from the run -> scores zero; q3 skipped
    assert res.n_evaluated == 2 and res.n_skipped == 1
    assert res.per_query["q2"]["MRR@10"] == 0.0 and res.mean["MRR@10"] == pytest.approx(0.5)


def test_evaluate_runs_the_real_run_not_hardcoded_data_regression():
    perfect = evaluate_run({"q1": ["a"], "q2": ["b"]}, {"q1": {"a": 1}, "q2": {"b": 1}})
    awful = evaluate_run({"q1": ["z"], "q2": ["z"]}, {"q1": {"a": 1}, "q2": {"b": 1}})
    assert perfect.mean["MRR@10"] == 1.0 and awful.mean["MRR@10"] == 0.0


def test_legacy_evaluator_wrapper():
    out = RetrievalEvaluator([1, 5]).evaluate({"q": ["x", "a"]}, {"q": ["a"]})
    assert out["MRR"] == 0.5 and out["Recall@1"] == 0.0 and out["Recall@5"] == 1.0


def test_bootstrap_and_paired_test():
    lo, hi = bootstrap_ci([0, 1, 1, 0, 1, 1, 1, 0, 1, 1])
    assert lo <= 0.7 <= hi
    same = paired_bootstrap([1, 0, 1, 1], [1, 0, 1, 1])
    assert same["mean_diff"] == 0 and same["p_value"] == 1.0
    better = paired_bootstrap([1] * 20, [0] * 20)
    assert better["mean_diff"] == 1.0 and better["p_value"] < 0.01
    with pytest.raises(ValueError):
        paired_bootstrap([1], [1, 2])


def test_report_warns_on_tiny_benchmarks():
    r = evaluate_run({"q1": ["a"]}, {"q1": {"a": 1}})
    assert "smoke test" in format_report(r)


# ------------------------------------------------------------------ retrieval
def test_bm25_ranks_pilot_positives_first():
    b = load_benchmark("data/benchmark_pilot")
    bm = BM25Retriever(b.corpus_ids, b.corpus_texts)
    run = {q["qid"]: [d for d, _ in bm.search(q["query"], 10)] for q in b.queries}
    res = evaluate_run(run, b.qrels)
    assert res.mean["Recall@10"] == 1.0                           # 10-doc corpus
    assert res.n_evaluated == 5 and 0 < res.mean["MRR@10"] <= 1.0
    assert run == {q["qid"]: [d for d, _ in bm.search(q["query"], 10)] for q in b.queries}      # deterministic


def test_bm25_is_punctuation_and_variant_robust():
    bm = BM25Retriever(["a", "b"], ["پاکستان کا قومی کھیل ہاکی ہے۔", "کرکٹ بہت مقبول کھیل ہے۔"])
    assert bm.search("قومی کھیل کیا ہے؟", 1)[0][0] == "a"
    assert bm.search("كھیل", 2)[0][1] >= 0                           # Arabic kaf query still matches Urdu keheh text


def test_bm25_hand_computed_and_never_negative():
    # 2 docs; term 'الف' only in d1 (n=1,N=2), tf=1, len=2 of avg 2 -> norm=k1; idf=ln(1+1.5/1.5)=ln2
    bm = BM25Retriever(["d1", "d2"], ["الف ب", "ج د"], remove_stopwords=False, k1=1.5, b=0.75)
    expected = math.log(2) * 1 * 2.5 / (1 + 1.5)
    assert bm.scores("الف")[0] == pytest.approx(expected) and bm.scores("الف")[1] == 0.0
    common = BM25Retriever(["a", "b", "c"], ["شہر اچھا", "شہر بڑا", "شہر پرانا"], remove_stopwords=False)
    assert (common.scores("شہر") >= 0).all()                      # rank_bm25 gave negative scores here
    assert BM25Retriever(["a"], ["x"]).scores("").tolist() == [0.0]


def _bow_encoder(vocab):
    idx = {w: i for i, w in enumerate(vocab)}

    def enc(texts):
        m = np.zeros((len(texts), len(vocab)), dtype=np.float32)
        for r, t in enumerate(texts):
            for w in t.split():
                if w in idx:
                    m[r, idx[w]] += 1
        return m
    return enc


def test_dense_retriever_ranking_and_cache(tmp_path):
    texts = ["اسلام آباد دارالحکومت", "کراچی بندرگاہ", "لاہور ثقافت"]
    enc = _bow_encoder(["اسلام", "آباد", "دارالحکومت", "کراچی", "بندرگاہ", "لاہور", "ثقافت"])
    calls = []
    r1 = DenseRetriever(["a", "b", "c"], texts, lambda x: (calls.append(1), enc(x))[1], "m", cache_dir=tmp_path)
    assert r1.search("دارالحکومت", 1)[0][0] == "a"
    n = len(calls)
    DenseRetriever(["a", "b", "c"], texts, lambda x: (calls.append(1), enc(x))[1], "m", cache_dir=tmp_path)
    assert len(calls) == n                                    # second construction served from the on-disk cache


def test_rrf_and_hybrid():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])
    assert [d for d, _ in fused][:2] in (["a", "b"], ["b", "a"]) and {d for d, _ in fused} == {"a", "b", "c", "d"}
    assert reciprocal_rank_fusion([["a"], ["b"]], weights=[2.0, 1.0])[0][0] == "a"
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], weights=[1, 2])

    class Fixed:
        def __init__(self, ids):
            self.ids = ids

        def search(self, q, k=10):
            return [(d, 1.0) for d in self.ids][:k]

    assert HybridRetriever(Fixed(["x", "y"]), Fixed(["y", "x"])).search("q", 1)[0][0] in {"x", "y"}


# ------------------------------------------------------------------ groundedness proxy
def test_groundedness_flags_swapped_entity_and_negation():
    ctx = "علامہ اقبال 9 نومبر 1877 کو سیالکوٹ میں پیدا ہوئے۔"
    p = LexicalGroundednessProxy()
    ok = p.analyze("علامہ اقبال سیالکوٹ میں پیدا ہوئے۔", ctx)
    assert ok.fully_supported and ok.score == 1.0
    wrong = p.analyze("علامہ اقبال لاہور میں پیدا ہوئے۔", ctx)
    assert not wrong.fully_supported and "لاہور" in wrong.unsupported
    assert wrong.score > 0.7                                      # the graded score alone would have looked fine
    neg = p.analyze("علامہ اقبال سیالکوٹ میں پیدا نہیں ہوئے۔", ctx)
    assert not neg.fully_supported and "نہیں" in neg.unsupported
    assert not p.analyze("علامہ اقبال 1900 کو سیالکوٹ میں پیدا ہوئے۔", ctx).fully_supported


def test_groundedness_known_limits_are_documented_by_tests():
    ctx = "علامہ اقبال سیالکوٹ میں پیدا ہوئے۔"
    p = LexicalGroundednessProxy()
    assert p.analyze(ctx, ctx).fully_supported                    # verbatim copy passes: it is a proxy, not faithfulness
    assert not p.analyze("اقبال کی جائے پیدائش سیالکوٹ تھی۔", ctx).fully_supported      # valid paraphrase is flagged
    assert p.analyze("", ctx).score == 0.0