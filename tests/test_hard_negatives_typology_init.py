import numpy as np
import pytest

from urdu_rag.core.embedding_init import (
    _bytes_to_unicode,
    apply_embedding_init,
    bytelevel_token_to_text,
    random_init,
    subword_mean_init,
    token_texts_from_tokenizer,
)
from urdu_rag.core.hard_negatives import BM25HardNegativeMiner
from urdu_rag.core.tokenization import fertility, train_bpe
from urdu_rag.core.typology import TypologicalAligner, observed_only_distance, procrustes_align

CORPUS = ["اسلام آباد پاکستان کا دارالحکومت ہے۔ یہ شہر 1960 کی دہائی میں تعمیر کیا گیا تھا۔",     # relevant: contains the positive
          "کراچی پاکستان کا سب سے بڑا شہر ہے۔",
          "اسلام نے مذہب کے لیے دین کا لفظ استعمال کیا ہے۔ یہ کون سا مفہوم ہے؟",
          "ہاکی پاکستان کا قومی کھیل ہے۔"] + [f"موضوع نمبر {i} کا ذکر ہے" for i in range(30)]
Q = "پاکستان کا دارالحکومت کون سا شہر ہے؟"
POS = "اسلام آباد پاکستان کا دارالحکومت ہے۔"


# ------------------------------------------------------------------ hard negatives
def test_relevant_passage_is_never_mined_as_negative_regression():
    m = BM25HardNegativeMiner(CORPUS)
    trips = m.mine_triplets([Q], [POS], k_negatives=3)
    negs = [n for _, _, n in trips]
    assert len(negs) == 3 and CORPUS[0] not in negs                # the original miner returned this relevant passage
    assert m.stats["contains_or_inside_positive"] >= 1


def test_function_words_no_longer_drive_the_ranking():
    negs = [n for _, _, n in BM25HardNegativeMiner(CORPUS).mine_triplets([Q], [POS], k_negatives=1)]
    assert "کراچی" in negs[0]                                       # shares 'پاکستان' and 'شہر', not just 'کا/کون/سا'


def test_answer_string_excludes_hidden_positives():
    corpus = ["حکومت کا مرکز اسلام آباد میں ہے۔", "کراچی بندرگاہ ہے۔", "لاہور ثقافت کا شہر ہے۔"]
    q, pos = "پاکستان کا دارالحکومت کون سا شہر ہے؟", "اسلام آباد پاکستان کا دارالحکومت ہے۔"
    with_answer = BM25HardNegativeMiner(corpus).mine_triplets([q], [pos], k_negatives=3, answers=["اسلام آباد"])
    assert all("اسلام آباد" not in n for _, _, n in with_answer)
    without = BM25HardNegativeMiner(corpus).mine_triplets([q], [pos], k_negatives=3)
    assert any("اسلام آباد" in n for _, _, n in without)


def test_near_duplicates_skip_top_and_filter_hook():
    pos = "کراچی پاکستان کا سب سے بڑا شہر ہے"
    corpus = [pos + " اور بندرگاہ", "لاہور پاکستان کا ثقافتی شہر ہے", "ملتان پاکستان کا قدیم شہر ہے", "پشاور پاکستان کا تاریخی شہر ہے"]
    m = BM25HardNegativeMiner(corpus)
    assert all(n != corpus[0] for _, _, n in m.mine_triplets(["پاکستان کا سب سے بڑا شہر"], [pos], k_negatives=3, max_overlap=0.7))
    all_negs = [n for _, _, n in BM25HardNegativeMiner(corpus).mine_triplets(["پاکستان شہر"], [pos], k_negatives=3, max_overlap=1.1)]
    skipped = [n for _, _, n in BM25HardNegativeMiner(corpus).mine_triplets(["پاکستان شہر"], [pos], k_negatives=3, skip_top=1, max_overlap=1.1)]
    assert skipped[0] != all_negs[0]
    rejected = BM25HardNegativeMiner(corpus).mine_triplets(["پاکستان شہر"], [pos], k_negatives=3, max_overlap=1.1,
                                                            is_false_negative=lambda q, c: "لاہور" in c)
    assert all("لاہور" not in n for _, _, n in rejected)


def test_miner_validates_inputs_and_survives_scarcity():
    with pytest.raises(ValueError):
        BM25HardNegativeMiner(CORPUS).mine_triplets(["a", "b"], ["x"])
    assert len(BM25HardNegativeMiner(["الف", "ب"]).mine_triplets(["الف"], ["الف"], k_negatives=5)) <= 1


# ------------------------------------------------------------------ typology
def _feat(vals):
    return lambda lang: np.array(vals[lang], dtype=float)


def test_observed_only_distance_ignores_missing_regression():
    nan = np.nan
    a = np.array([1.0, 0.0] * 20 + [nan] * 10)
    b = np.array([1.0, 0.0] * 20 + [1.0] * 10)       # the original code would turn a's NaNs into 0.0 and count these 10 features
    d, n = observed_only_distance(a, b, min_overlap=20)
    assert d == 0.0 and n == 40
    assert np.isnan(observed_only_distance(a, np.array([nan] * 45 + [1.0] * 5), 20)[0])


def test_aligner_ranks_by_observed_features_and_reports_coverage():
    nan = np.nan
    base = np.array([1.0, 0.0] * 20)
    feats = {"tgt": np.r_[base, [nan] * 10], "near": np.r_[base + 0.05, [1.0] * 10], "far": np.r_[1 - base, [0.0] * 10],
             "sparse": np.r_[[nan] * 40, [1.0] * 10]}
    al = TypologicalAligner("tgt", ["far", "near", "sparse"], feature_fn=_feat(feats), min_overlap=20)
    res = al.compute_distances()
    assert [r.anchor for r in res][:2] == ["near", "far"] and np.isnan(res[-1].mean_abs_diff)
    assert res[0].n_features == 40 and res[0].coverage == pytest.approx(40 / 50)
    assert al.closest().anchor == "near"
    with pytest.raises(ValueError):
        TypologicalAligner("tgt", ["sparse"], feature_fn=_feat(feats)).closest()


def test_procrustes_recovers_rotation_and_refuses_underdetermined_regression():
    pytest.importorskip("scipy")
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.normal(size=(20, 20)))
    X = rng.normal(size=(200, 20))
    assert np.allclose(procrustes_align(X, X @ Q), Q, atol=1e-6)
    with pytest.raises(ValueError, match="under-determined"):
        procrustes_align(rng.normal(size=(1, 131)), rng.normal(size=(1, 131)))     # what the original did
    with pytest.raises(ValueError):
        procrustes_align(X, X[:100])


def test_real_uriel_data_hindi_is_closest_to_urdu():
    try:
        import lang2vec.lang2vec  # noqa: F401
    except (ImportError, FileNotFoundError):
        pytest.skip("lang2vec data files missing on this environment")
    res = TypologicalAligner("urd", ["hin", "fas", "eng"]).compute_distances()
    assert res[0].anchor == "hin" and 0 < res[0].coverage <= 1


# ------------------------------------------------------------------ embedding init and tokenizer
def _to_bytelevel(text: str) -> str:
    table = _bytes_to_unicode()
    return "".join(table[b] for b in text.encode("utf-8"))


def test_bytelevel_decoding():
    assert bytelevel_token_to_text(_to_bytelevel("پاکستان")) == "پاکستان"
    assert bytelevel_token_to_text("\u0120hello") == " hello"
    assert bytelevel_token_to_text(_to_bytelevel("ا")[:1]) is None            # incomplete UTF-8 sequence
    assert token_texts_from_tokenizer(["<pad>", _to_bytelevel("اور")], {"<pad>"}) == [None, "اور"]


def test_subword_mean_init_semantics():
    rng = np.random.default_rng(0)
    old = rng.normal(size=(10, 4)).astype(np.float32)
    enc = {"a": [1], "bc": [2, 3], "oob": [99, 4]}.get
    new, stats = subword_mean_init(old, ["a", "bc", "zzz", None, "oob"], lambda s: enc(s, []), seed=1)
    assert np.allclose(new[0], old[1]) and np.allclose(new[1], old[[2, 3]].mean(0)) and np.allclose(new[4], old[4])
    assert stats == {"mean": 3, "random_fallback": 2}
    again, _ = subword_mean_init(old, ["a", "bc", "zzz", None, "oob"], lambda s: enc(s, []), seed=1)
    assert np.array_equal(new, again)


def test_random_init_matches_old_statistics():
    old = np.random.default_rng(0).normal(0.3, 2.0, size=(5000, 8)).astype(np.float32)
    new = random_init(old, 4000, seed=0)
    assert new.shape == (4000, 8) and abs(new.mean() - old.mean()) < 0.1 and abs(new.std() - old.std()) < 0.1


def test_wechsel_is_honestly_unimplemented_and_strategy_validated():
    with pytest.raises(NotImplementedError):
        apply_embedding_init(None, None, None, strategy="wechsel")
    with pytest.raises(ValueError):
        apply_embedding_init(None, None, None, strategy="nonsense")


def test_bpe_vocab_size_matters_for_urdu_fertility(tmp_path):
    sents = ["پاکستان کا دارالحکومت اسلام آباد ہے", "علامہ اقبال سیالکوٹ میں پیدا ہوئے", "ہاکی پاکستان کا قومی کھیل ہے",
             "دریائے سندھ پاکستان کا سب سے لمبا دریا ہے", "فیصل مسجد اسلام آباد میں واقع ہے", "لاہور ایک تاریخی اور ثقافتی شہر ہے"] * 40
    f = tmp_path / "c.txt"
    f.write_text("\n".join(sents), encoding="utf-8")
    small, large = train_bpe([f], vocab_size=270), train_bpe([f], vocab_size=700)
    assert small.get_vocab_size() <= 270 and large.get_vocab_size() <= 700
    text = "پاکستان کا دارالحکومت اسلام آباد ہے"
    assert large.decode(large.encode(text).ids) == text                       # byte-level round trip
    fs, fl = (fertility(lambda t, k=k: k.encode(t).tokens, sents) for k in (small, large))
    assert fl < fs                                                            # a tiny byte-level vocab fragments Urdu words


# ------------------------------------------------------------------ console-script import shadowing (found only by running the real CLI)
def test_lang2vec_import_survives_a_shadowing_script_dir_regression(tmp_path):
    """Emulate a console script: bin/ first on sys.path, containing the stray lang2vec.py that lang2vec installs."""
    import subprocess
    import sys
    import textwrap

    try:
        import lang2vec.lang2vec  # noqa: F401
    except (ImportError, FileNotFoundError):
        pytest.skip("lang2vec data files missing on this environment")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "lang2vec.py").write_text("raise RuntimeError('shadowed: the stray script was imported instead of the package')\n")
    code = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(bindir)!r})
        sys.argv = [{str(bindir / 'urdu-rag')!r}]
        from urdu_rag.core.typology import lang2vec_features
        print(len(lang2vec_features('urd')))
    """)
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-400:]
    assert r.stdout.strip() == "131"


def test_real_console_script_runs_align_typology(tmp_path):
    """End-to-end through the installed `urdu-rag` executable (not CliRunner)."""
    import shutil
    import subprocess

    try:
        import lang2vec.lang2vec  # noqa: F401
    except (ImportError, FileNotFoundError):
        pytest.skip("lang2vec data files missing on this environment")
    exe = shutil.which("urdu-rag")
    if exe is None:
        pytest.skip("urdu-rag executable not installed (run `pip install -e .`)")
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1]
    r = subprocess.run([exe, "align-typology", "--config", str(root / "configs" / "phase1_typology.yaml"), "--out", str(tmp_path / "d.json")],
                       capture_output=True, text=True, timeout=180, cwd=tmp_path)
    assert r.returncode == 0, (r.stdout + r.stderr)[-600:]
    assert "urd-hin" in r.stdout
