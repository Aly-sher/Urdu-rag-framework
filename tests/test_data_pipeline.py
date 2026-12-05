import csv
import random

import numpy as np
import pytest
from typer.testing import CliRunner

from urdu_rag.cli import app
from urdu_rag.core.corpus import read_jsonl, write_jsonl
from urdu_rag.data.dedup import dedup_exact, jaccard, near_duplicates, shingles
from urdu_rag.data.langid import HeuristicLangID
from urdu_rag.data.licences import check_passages, load_register, validate_register
from urdu_rag.data.pii import scrub
from urdu_rag.data.pipeline import CleanConfig, clean_documents, clean_file
from urdu_rag.data.quality import QualityConfig, assess, repair_reversed_line
from urdu_rag.data.report import data_report, format_markdown
from urdu_rag.data.sources import fetch_hf_documents

runner = CliRunner()
GOOD = "یہ ایک بہت اچھا گھر ہے اور اس میں چار کمرے ہیں اور باغ بھی ہے۔"
D1 = "پاکستان کا دارالحکومت اسلام آباد ہے۔ یہ شہر پہاڑوں کے دامن میں واقع ہے اور بہت خوبصورت ہے۔ اس میں بہت سے باغات اور پارک ہیں۔ لوگ یہاں سیر کے لیے آتے ہیں اور خوش ہوتے ہیں۔"
D2 = "علامہ اقبال سیالکوٹ میں پیدا ہوئے تھے۔ وہ ایک مشہور شاعر اور فلسفی تھے اور ان کی شاعری بہت مقبول ہے۔ انہوں نے پاکستان کا خواب دیکھا تھا اور اس کے لیے کام کیا تھا۔"
D6 = "کراچی پاکستان کا سب سے بڑا شہر ہے۔ یہ شہر سمندر کے کنارے واقع ہے اور بہت مصروف ہے۔ یہاں بہت سے لوگ رہتے ہیں اور کام کرتے ہیں۔"


# ---------------------------------------------------------------- quality gate
def test_good_text_passes_and_metrics_are_reported():
    r = assess(GOOD)
    assert r.ok and r.reasons == [] and r.metrics["arabic_letter_ratio"] > 0.95 and r.metrics["function_word_rate"] > 0.2


@pytest.mark.parametrize("text,reason", [
    ("مختصر", "too_short"),
    ("This is an English document that is long enough to pass the length check easily.", "low_arabic_script_ratio"),
    ("1234 5678 9012 3456 7890 1234 5678 ایک دو", "too_many_symbols_or_digits"),
    ("\n".join(["یہ ایک ہی لائن ہے اور یہ بار بار آتی ہے۔"] * 6), "repeated_lines"),
    ("کتاب قلم دروازہ کھڑکی میز کرسی " * 6, "low_function_word_rate"),
])
def test_quality_gate_rejections(text, reason):
    r = assess(text)
    assert not r.ok and reason in r.reasons


@pytest.mark.parametrize("how", ["whole_line", "letters_in_words", "word_order"])
def test_reversed_text_is_detected_and_repaired(how):
    words = GOOD.split()
    broken = {"whole_line": GOOD[::-1], "letters_in_words": " ".join(w[::-1] for w in words),
              "word_order": " ".join(reversed(words))}[how]
    fixed, used = repair_reversed_line(broken)
    assert used == how and fixed == GOOD
    r = assess(broken)
    assert r.ok and how in r.repairs and r.text == GOOD


def test_multi_sentence_reversed_text_and_order_signals():
    fixed, used = repair_reversed_line(D6[::-1])
    assert used == "whole_line" and fixed == D6
    no_punct = "یہ ایک بہت اچھا گھر ہے اور اس میں چار کمرے ہیں"                 # no terminal mark: auxiliary-verb position decides
    assert repair_reversed_line(no_punct) == (no_punct, None)
    flipped = " ".join(reversed(no_punct.split()))
    assert repair_reversed_line(flipped) == (no_punct, "word_order")
    assert repair_reversed_line("یہ ایک کتاب")[1] is None                       # short lines are never reordered


def test_function_word_counting_alone_cannot_see_word_order_regression():
    """A bag of words is order-blind: this documents why _order_reversed exists."""
    from urdu_rag.data.quality import _function_hits
    assert _function_hits(GOOD) == _function_hits(" ".join(reversed(GOOD.split())))


def test_correct_text_is_not_touched_and_repair_can_be_disabled():
    assert repair_reversed_line(GOOD) == (GOOD, None)
    assert assess(GOOD[::-1], QualityConfig(repair_reversed=False)).text == GOOD[::-1]


def test_presentation_forms_are_folded_not_rejected():
    pres = "\ufedf\ufeb4\ufe8e\ufee5 \ufedf\ufeb4\ufe8e\ufee5 \ufedf\ufeb4\ufe8e\ufee5 \ufedf\ufeb4\ufe8e\ufee5 \ufedf\ufeb4\ufe8e\ufee5 \ufedf\ufeb4\ufe8e\ufee5 \ufedf\ufeb4\ufe8e\ufee5 اور"
    r = assess(pres)
    assert "presentation_forms_folded" in r.repairs and r.metrics["presentation_ratio"] > 0.5 and r.metrics["arabic_letter_ratio"] > 0.95


# ---------------------------------------------------------------- language id
@pytest.mark.parametrize("text,label", [
    (D1, "urdu"),
    ("این کتاب برای من است و این خانه نیست و آن مرد با من می آید", "persian"),
    ("هذا الكتاب في المكتبة على الطاولة وهو من أفضل الكتب", "arabic"),
    ("میرا گھر لاہور وچ اے تے اوہ دا بھرا نوں ملن گیا", "punjabi"),
    ("This is plainly English text with no Urdu at all in it.", "unknown"),
    ("ٹماٹر", "urdu"),
    ("", "unknown"),
])
def test_heuristic_language_id(text, label):
    assert HeuristicLangID().predict(text).label == label


# ---------------------------------------------------------------- deduplication
def _pseudo_text(seed, n=100):
    rng = random.Random(seed)
    letters = "ابتپثجچحخدذرزسشصضطظعغفقکگلمنوہیے"
    return " ".join("".join(rng.choice(letters) for _ in range(rng.randint(3, 7))) for _ in range(n))


def test_exact_dedup_ignores_spacing_punctuation_and_diacritics():
    texts = [D1, "  پاکستان کا   دارالحکومت اسلام آباد ہے۔ " + D1.split("۔ ", 1)[1], "کِچھ اور مختلف بات ہے", D1]
    keep, dropped = dedup_exact(texts)
    assert keep == [0, 2] and dropped == [1, 3]


def test_near_duplicates_are_found_and_distinct_texts_are_kept():
    a = _pseudo_text(1)
    words = a.split()
    b = " ".join(words[:50] + ["بدلا"] + words[51:])             # one word changed out of 100
    c = _pseudo_text(2)
    assert jaccard(shingles(a), shingles(b)) > 0.85
    assert near_duplicates([a, b, c]) == [1]
    assert near_duplicates([a, c, a]) == [2]
    assert near_duplicates([a, b, c], threshold=0.99) == []        # verified candidates only: a stricter threshold keeps both


def test_lsh_recall_at_the_threshold_regression():
    """Pairs at Jaccard about 0.81 (two words changed in 100). The original 10x12 banding found only about half of them."""
    pairs = []
    for seed in range(40):
        w = _pseudo_text(100 + seed).split()
        v = list(w)
        v[25], v[75] = "بدلا", "نیا"
        pairs.append((" ".join(w), " ".join(v)))
    assert all(0.78 < jaccard(shingles(a), shingles(b)) < 0.85 for a, b in pairs)
    found = lambda bands: sum(near_duplicates([a, b], bands=bands) == [1] for a, b in pairs) / len(pairs)  # noqa: E731
    assert found(20) >= 0.95
    assert found(10) < 0.8                                                        # documents why the default changed


def test_near_duplicate_detection_is_deterministic_and_validates_bands():
    texts = [_pseudo_text(i % 3) for i in range(9)]
    assert near_duplicates(texts) == near_duplicates(texts)
    with pytest.raises(ValueError):
        near_duplicates(texts, num_perm=120, bands=7)
    assert shingles("مختصر").dtype == np.uint64 and len(shingles("")) == 1


# ---------------------------------------------------------------- PII
@pytest.mark.parametrize("text,label", [
    ("نمبر 0300-1234567 ہے", "PHONE"), ("نمبر 0300 1234567", "PHONE"), ("نمبر 03001234567", "PHONE"),
    ("+92 300 1234567", "PHONE"), ("+92-300-1234567", "PHONE"), ("0092 300 1234567", "PHONE"),
    ("فون ٠٣٠٠-١٢٣٤٥٦٧", "PHONE"), ("فون ۰۳۰۰-۱۲۳۴۵۶۷", "PHONE"), ("دفتر 042-35761234", "PHONE"),
    ("کارڈ 35202-1234567-1", "CNIC"), ("کارڈ 3520212345671", "CNIC"), ("کارڈ ٣٥٢٠٢-١٢٣٤٥٦٧-١", "CNIC"),
    ("ای میل ali.khan@example.com پر", "EMAIL"), ("اکاؤنٹ PK36SCBL0000001123456702 ہے", "IBAN"),
])
def test_pii_is_scrubbed(text, label):
    out, counts = scrub(text)
    assert f"[{label}]" in out and counts[label] >= 1
    assert not any(ch.isdigit() for ch in out.replace("[", "").replace("]", "")) or label == "IBAN"


@pytest.mark.parametrize("text", ["سال 1947 میں", "قیمت 1500 روپے ہے", "14 اگست 2024 کو", "انیس سو سینتالیس", "صفحہ 42 پر دیکھیں", "تاریخ 03-12-2024"])
def test_ordinary_numbers_are_left_alone(text):
    out, counts = scrub(text)
    assert out == text and not counts


# ---------------------------------------------------------------- pipeline
def _docs():
    return [
        {"id": "d1", "text": D1, "source": "src_a", "license": "CC BY-SA 4.0"},
        {"id": "d2", "text": D2, "source": "src_a", "license": "CC BY-SA 4.0"},
        {"id": "d3", "text": D1.replace("اسلام آباد", "اسلام   آباد"), "source": "src_b", "license": "ODC-By 1.0"},   # exact duplicate of d1
        {"id": "d4", "text": "This is an English document that is long enough to pass the length check easily.", "source": "src_b"},
        {"id": "d5", "text": "کتاب قلم دروازہ کھڑکی میز کرسی " * 6, "source": "src_b"},
        {"id": "d6", "text": D6[::-1], "source": "src_b"},                                                          # reversed: repaired
        {"id": "d7", "text": "میرا نمبر 0300-1234567 ہے اور ای میل ali@example.com ہے۔ آپ مجھ سے کسی بھی وقت رابطہ کر سکتے ہیں اور میں آپ کی مدد کروں گا۔ شناختی کارڈ 35202-1234567-1 ہے۔", "source": "src_a"},
        {"id": "d8", "text": "میرا گھر لاہور وچ اے تے اوہ دا بھرا نوں ملن گیا اے اور اوہ دا کم بھی اے", "source": "src_b"},         # Shahmukhi Punjabi
        {"id": "d9", "text": "مختصر", "source": "src_b"},
    ]


def test_pipeline_funnel_is_consistent_and_every_stage_does_its_job():
    res = clean_documents(_docs(), CleanConfig(near_dedup=False))
    st = {s.name: s for s in res.stages}
    assert st["quality_gate"].n_in == 9 and st["quality_gate"].n_out == 6                      # english, garbled, too short removed
    assert st["quality_gate"].repairs["whole_line"] == 1 and "repaired:whole_line" not in st["quality_gate"].reasons
    assert st["language_id"].reasons["lang:punjabi"] == 1 and st["language_id"].n_out == 5
    assert st["exact_dedup_docs"].reasons["exact_duplicate"] == 1 and st["exact_dedup_docs"].n_out == 4
    for a, b in zip(res.stages, res.stages[1:]):
        assert a.n_out == b.n_in                                                                # no document vanishes between stages
    assert {p["doc_id"] for p in res.passages} == {"d1", "d2", "d6", "d7"}
    assert any("کراچی" in p["text"] for p in res.passages)                                       # the reversed doc was repaired, not dropped
    blob = " ".join(p["text"] for p in res.passages)
    assert "0300" not in blob and "@" not in blob and "35202" not in blob and "[PHONE]" in blob and "[EMAIL]" in blob and "[CNIC]" in blob
    assert res.pii_counts["PHONE"] == 1 and res.pii_counts["EMAIL"] == 1 and res.pii_counts["CNIC"] == 1
    assert len({p["id"] for p in res.passages}) == len(res.passages)
    assert all(p["source"] and p["chars"] == len(p["text"]) for p in res.passages)
    stages_with_samples = {r["stage"] for r in res.removed_sample}
    assert {"quality_gate", "language_id", "exact_dedup_docs"} <= stages_with_samples


def test_pipeline_normalises_text():
    res = clean_documents([{"id": "x", "text": "هم كتاب پڑھتے ہیں اور بہت خوش ہیں۔ یہ ایک اچھی بات ہے اور ہم سب جانتے ہیں۔", "source": "s"}], CleanConfig(near_dedup=False))
    assert "ہم کتاب" in res.passages[0]["text"]                                                   # Arabic heh and kaf normalised


def test_pipeline_passage_near_dedup():
    base = " ".join(w if i % 4 else "ہے" for i, w in enumerate(_pseudo_text(5, 120).split()))
    words = base.split()
    variant = " ".join(words[:60] + ["بدلا"] + words[61:])
    docs = [{"id": "a", "text": base, "source": "s"}, {"id": "b", "text": variant, "source": "s"}]
    on = clean_documents(docs, CleanConfig(max_chars=5000))
    off = clean_documents(docs, CleanConfig(max_chars=5000, near_dedup=False))
    assert len(off.passages) == 2 and len(on.passages) == 1 and on.stages[-1].reasons["near_duplicate"] == 1


def test_clean_file_outputs_manifest_and_is_deterministic(tmp_path):
    src = tmp_path / "docs.jsonl"
    write_jsonl(src, _docs())
    m1 = clean_file(src, tmp_path / "o1")
    m2 = clean_file(src, tmp_path / "o2")
    assert m1["output_sha256"] == m2["output_sha256"] and m1["input_sha256"] == m2["input_sha256"]
    assert m1["n_documents_in"] == 9 and m1["n_passages_out"] == len(list(read_jsonl(tmp_path / "o1" / "passages.jsonl")))
    for name in ("passages.jsonl", "funnel.json", "removed_sample.jsonl", "manifest.json"):
        assert (tmp_path / "o1" / name).exists()
    bad = tmp_path / "bad.jsonl"
    write_jsonl(bad, [{"text": "no id"}])
    with pytest.raises(ValueError, match="id"):
        clean_file(bad, tmp_path / "o3")


def test_report_contains_funnel_and_mix(tmp_path):
    src = tmp_path / "docs.jsonl"
    write_jsonl(src, _docs())
    clean_file(src, tmp_path / "o")
    rep = data_report(tmp_path / "o" / "passages.jsonl", tmp_path / "o" / "funnel.json")
    assert rep["n_passages"] > 0 and set(rep["sources"]) <= {"src_a", "src_b"} and "funnel" in rep
    md = format_markdown(rep)
    assert "Cleaning funnel" in md and "quality_gate" in md and "CC BY-SA 4.0" in md
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert data_report(empty) == {"n_passages": 0} and format_markdown({"n_passages": 0}) == "No passages."


# ---------------------------------------------------------------- licence register
def test_repository_register_is_valid_and_covers_planned_sources():
    assert validate_register("docs/licence_register.csv") == []
    reg = load_register("docs/licence_register.csv")
    assert {"wikipedia_ur", "fineweb2_urd_Arab", "belebele_urd", "partner_documents_example"} <= set(reg)
    assert reg["partner_documents_example"]["redistribution"] == "no"
    assert all(r["verified"] == "no" for r in reg.values())                  # nothing is marked verified until a person checks it


def test_register_validation_catches_problems(tmp_path):
    p = tmp_path / "r.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source_id", "name", "url", "licence", "redistribution", "attribution", "retrieved_on", "verified", "notes"])
        w.writerow(["a", "A", "", "MIT", "yes", "", "", "yes", ""])
        w.writerow(["a", "A again", "", "MIT", "maybe", "", "", "perhaps", ""])
        w.writerow(["b", "B", "", "", "yes", "", "", "no", ""])
    problems = validate_register(p)
    assert any("duplicate" in x for x in problems) and any("redistribution" in x for x in problems)
    assert any("verified" in x for x in problems) and any("licence is empty" in x for x in problems)
    q = tmp_path / "q.csv"
    q.write_text("source_id,name\nx,y\n", encoding="utf-8")
    assert "missing columns" in validate_register(q)[0]


def test_check_passages_flags_unregistered_and_blocked_sources(tmp_path):
    pas = tmp_path / "p.jsonl"
    write_jsonl(pas, [{"id": "1", "text": "x", "source": "wikipedia_ur"}, {"id": "2", "text": "y", "source": "mystery"},
                      {"id": "3", "text": "z", "source": "partner_documents_example"}])
    r = check_passages(pas, "docs/licence_register.csv")
    assert r["unregistered"] == ["mystery"] and r["not_redistributable_or_unknown"] == ["partner_documents_example"] and not r["ok_to_publish"]


# ---------------------------------------------------------------- sources and CLI
class _FakeStream:
    def __init__(self, rows):
        self.rows = rows

    def shuffle(self, seed, buffer_size):
        rows = list(self.rows)
        random.Random(seed).shuffle(rows)
        return iter(rows)


def test_fetch_hf_documents_is_bounded_seeded_and_tagged(tmp_path):
    rows = [{"id": f"r{i}", "text": f"متن {i}", "url": f"http://x/{i}"} for i in range(50)]
    loader = lambda ds, cfg, sp: _FakeStream(rows)  # noqa: E731
    out1, out2, out3 = tmp_path / "a.jsonl", tmp_path / "b.jsonl", tmp_path / "c.jsonl"
    kw = dict(source_id="fw2", license_text="ODC-By 1.0", loader=loader)
    assert fetch_hf_documents(out1, "ds", "urd_Arab", samples=10, seed=1, **kw) == 10
    fetch_hf_documents(out2, "ds", "urd_Arab", samples=10, seed=1, **kw)
    fetch_hf_documents(out3, "ds", "urd_Arab", samples=10, seed=2, **kw)
    a = list(read_jsonl(out1))
    assert a == list(read_jsonl(out2)) and a != list(read_jsonl(out3))
    assert a[0]["source"] == "fw2" and a[0]["license"] == "ODC-By 1.0" and a[0]["id"].startswith("fw2-r")


def test_cli_fetch_hf_is_wired(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr("urdu_rag.data.sources.fetch_hf_documents", lambda *a, **k: seen.update(args=a) or 5)
    r = runner.invoke(app, ["fetch-hf", "--dataset", "HuggingFaceFW/fineweb-2", "--config", "urd_Arab", "--samples", "7", "--seed", "3",
                            "--source-id", "fineweb2_urd_Arab", "--license", "ODC-By 1.0", "--out", str(tmp_path / "o.jsonl")])
    assert r.exit_code == 0 and "wrote 5" in r.output
    assert seen["args"][1:4] == ("HuggingFaceFW/fineweb-2", "urd_Arab", 7) and seen["args"][4] == 3


def test_cli_clean_report_and_licence_checks(tmp_path):
    src = tmp_path / "docs.jsonl"
    docs = [{**d, "source": "wikipedia_ur"} for d in _docs()]
    write_jsonl(src, docs)
    out = tmp_path / "clean"
    r = runner.invoke(app, ["clean", "--in", str(src), "--out-dir", str(out)])
    assert r.exit_code == 0 and "9 documents" in r.output
    rep = runner.invoke(app, ["data-report", "--passages", str(out / "passages.jsonl"), "--funnel", str(out / "funnel.json"), "--out-md", str(tmp_path / "R.md")])
    assert rep.exit_code == 0 and "Cleaning funnel" in (tmp_path / "R.md").read_text(encoding="utf-8")
    assert runner.invoke(app, ["validate-licences"]).exit_code == 0
    ok = runner.invoke(app, ["check-licences", "--passages", str(out / "passages.jsonl")])
    assert ok.exit_code == 0 and "licence not yet verified" in ok.output
    bad = tmp_path / "bad.jsonl"
    write_jsonl(bad, [{"id": "1", "text": "x", "source": "not_in_register"}])
    assert runner.invoke(app, ["check-licences", "--passages", str(bad)]).exit_code == 1
    strict = runner.invoke(app, ["check-licences", "--passages", str(out / "passages.jsonl"), "--strict"])
    assert strict.exit_code == 1                                              # strict also requires a person to have verified the licence


def test_cli_dedup_and_scrub_pii(tmp_path):
    rows = tmp_path / "p.jsonl"
    a = _pseudo_text(7)
    words = a.split()
    write_jsonl(rows, [{"id": "1", "text": a}, {"id": "2", "text": a}, {"id": "3", "text": " ".join(words[:40] + ["بدلا"] + words[41:])},
                       {"id": "4", "text": _pseudo_text(8)}])
    out = tmp_path / "d.jsonl"
    r = runner.invoke(app, ["dedup", "--in", str(rows), "--out", str(out)])
    assert r.exit_code == 0 and "removed 1 exact and 1 near" in r.output and [x["id"] for x in read_jsonl(out)] == ["1", "4"]
    r2 = runner.invoke(app, ["dedup", "--in", str(rows), "--out", str(out), "--exact-only"])
    assert [x["id"] for x in read_jsonl(out)] == ["1", "3", "4"] and r2.exit_code == 0
    pii = tmp_path / "pii.jsonl"
    write_jsonl(pii, [{"id": "1", "text": "فون 0300-1234567 اور ali@example.com"}])
    out2 = tmp_path / "pii_out.jsonl"
    assert runner.invoke(app, ["scrub-pii", "--in", str(pii), "--out", str(out2)]).exit_code == 0
    assert list(read_jsonl(out2))[0]["text"] == "فون [PHONE] اور [EMAIL]"