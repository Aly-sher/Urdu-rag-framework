import json

import pytest

from urdu_rag.core.corpus import chunk_text, load_passages, passages_from_articles, read_jsonl, write_jsonl
from urdu_rag.core.data_processor import UrduDataProcessor, check_query_overlap


def test_chunking_keeps_sentences_whole_and_respects_size():
    sents = [f"یہ جملہ نمبر {i} ہے جو کافی لمبا ہے تاکہ ہم چنکنگ کو جانچ سکیں۔" for i in range(30)]
    chunks = chunk_text(" ".join(sents), max_chars=300)
    assert len(chunks) > 3
    assert all(len(c) <= 300 for c in chunks)
    assert all(c.endswith("۔") for c in chunks)                     # never cut mid-sentence
    assert " ".join(chunks).count("جملہ نمبر") == 30                  # nothing lost


def test_short_trailing_fragment_is_merged():
    text = "پہلا جملہ کافی لمبا ہے اور اس میں بہت سے الفاظ ہیں تاکہ حد پوری ہو جائے۔ آخر۔"
    assert len(chunk_text(text, max_chars=60, min_chars=20)) in (1, 2)


def test_passages_have_unique_ids_and_license(tmp_path):
    rows = list(passages_from_articles([{"id": 7, "title": "t", "text": "جملہ ایک۔ " * 80}], max_chars=200))
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == len(ids) and all(i.startswith("7#") for i in ids) and "CC BY-SA" in rows[0]["license"]
    p = tmp_path / "p.jsonl"
    write_jsonl(p, rows)
    got_ids, got_texts = load_passages(p)
    assert got_ids == ids and len(got_texts) == len(ids)


def test_load_passages_rejects_duplicates_and_bad_json(tmp_path):
    p = tmp_path / "dup.jsonl"
    write_jsonl(p, [{"id": "a", "text": "x"}, {"id": "a", "text": "y"}])
    with pytest.raises(ValueError, match="duplicate"):
        load_passages(p)
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": 1}\nnot json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="bad.jsonl:2"):
        list(read_jsonl(bad))


def test_urdu_filter_denominator_is_letters_only():
    proc = UrduDataProcessor()
    digits_heavy = "سال 1947 میں 14 اگست 2024 کو 75 سال 100 ہزار 5000 لوگ"
    assert proc.filter_by_urdu_heuristic([digits_heavy, "English only text here", "اردو متن"]) == [digits_heavy, "اردو متن"]


def test_decontamination_sees_through_orthographic_variants():
    ev = ["علامہ اقبال نو نومبر اٹھارہ سو ستتر کو سیالکوٹ میں پیدا ہوئے تھے"]
    variant = "عَلّامہ اقبال نو نومبر اٹھارہ سو ستتر كو سيالكوٹ میں پیدا ہوئے تھے۔ مزید تفصیل یہاں ہے"   # Arabic kaf/yeh, diacritics, punctuation
    unrelated = "ہاکی پاکستان کا قومی کھیل ہے اور اس کی تاریخ بہت پرانی اور شاندار ہے"
    clean, removed = UrduDataProcessor().decontaminate_with_report([variant, unrelated], ev, ngram_size=8)
    assert removed == [0] and clean == [unrelated]


def test_short_eval_text_is_matched_as_whole_sequence():
    ev = ["فیصل مسجد اسلام آباد میں ہے"]            # 5 tokens < ngram_size
    train = ["یہ بات مشہور ہے کہ فیصل مسجد اسلام آباد میں ہے اور بہت خوبصورت ہے", "مختلف موضوع پر بات"]
    _, removed = UrduDataProcessor().decontaminate_with_report(train, ev, ngram_size=8, min_tokens=4)
    assert removed == [0]


def test_query_overlap_guard_is_normalised():
    assert check_query_overlap(["پاکستان کا قومی کھیل کیا ہے؟"], ["پاکستان  کا قومی کھیل کیا ہے", "کچھ اور"]) == ["پاکستان  کا قومی کھیل کیا ہے"]
    assert check_query_overlap(["الف"], ["ب"]) == []


def test_jsonl_roundtrip_unicode(tmp_path):
    p = tmp_path / "x.jsonl"
    write_jsonl(p, [{"id": "1", "text": "اردو"}])
    assert json.loads(p.read_text(encoding="utf-8"))["text"] == "اردو"      # ensure_ascii=False