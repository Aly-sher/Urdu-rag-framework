import random

from urdu_rag.text.normalize import NormalizeConfig, normalize, split_sentences
from urdu_rag.text.tokenize import tokenize


def test_letter_variants_and_aspiration_heh_untouched():
    assert normalize("كتاب") == "کتاب"
    assert normalize("هم") == "ہم"
    assert normalize("بھائی") == "بھائی"


def test_digits_diacritics_joiners_presentation_forms():
    assert normalize("سال ٢٠٢٦ اور ۲۰۲۶") == "سال 2026 اور 2026"
    assert normalize("کِتَاب") == "کتاب"
    assert normalize("اردو\u200c  زبان") == "اردو زبان"
    assert normalize("اردو\u200cزبان", NormalizeConfig(zwnj="space")) == "اردو زبان"
    assert normalize("\ufedf\ufeb4\ufe8e\ufee5") == normalize("لسان")


def test_composed_letters_survive():
    assert normalize("آپ") == "آپ"
    assert normalize("مؤثر") == "مؤثر"


def test_idempotent_on_random_strings():
    alphabet = list("كيهکیہھآؤ٠١۲ٰ\u200c\u200d\u0640\u064e abc.۔؟")
    rng = random.Random(0)
    for _ in range(2000):
        t = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 20)))
        assert normalize(normalize(t)) == normalize(t)


def test_sentence_split_handles_urdu_punctuation_decimals_and_abbreviations():
    s = split_sentences("یہ پہلا جملہ ہے۔ کیا یہ دوسرا ہے؟ قیمت 3.5 روپے ہے۔ ٹھیک ہے!")
    assert len(s) == 4 and "3.5" in s[2]
    assert split_sentences("Dr. Ali came. Then he left.") == ["Dr. Ali came.", "Then he left."]


def test_tokenizer_strips_punctuation_regression_for_original_split_bug():
    # original code did text.split(' '): 'ہے؟' and 'ہے۔' never matched 'ہے'
    assert tokenize("ہے؟", remove_stopwords=False) == ["ہے"]
    assert tokenize("ہے۔", remove_stopwords=False) == ["ہے"]
    assert tokenize("پاکستان کا دارالحکومت؟") == ["پاکستان", "دارالحکومت"]


def test_negation_is_not_a_stopword():
    assert "نہیں" in tokenize("وہ نہیں آیا")