"""Unit tests for Tamil Unicode normalization and linguistic diagnostic helpers."""

from indicspeech.text.tamil_normalizer import (
    detect_repetition_hallucination,
    has_digits,
    has_latin_script,
    normalize_pair,
    normalize_tamil_text,
)


def test_nfc_canonicalizes_tamil_au_vowel():
    # NFD/decomposed ஒ + ள length mark (U+0B92 U+0BD7) vs precomposed ஔ (U+0B94)
    decomposed = "\u0b92\u0bd7வை"
    precomposed = "\u0b94வை"
    assert normalize_tamil_text(decomposed) == normalize_tamil_text(precomposed)
    assert normalize_tamil_text(decomposed) == "ஔவை"


def test_preserves_geminates_and_grantha_letters():
    # Geminates (ப்ப, க்க, த்த) and Grantha (ஜ, ஷ, ஸ, ஹ) must NEVER be collapsed
    sample = "பட்டம் படம் ஜன்னல் கஷ்டம் ஹலோ"
    assert normalize_tamil_text(sample) == sample


def test_strips_punctuation_and_zero_width_without_merging_words():
    raw = "வணக்கம்,\u200bதமிழ்-நாடு!  நன்றி."
    assert normalize_tamil_text(raw) == "வணக்கம் தமிழ் நாடு நன்றி"


def test_normalize_pair_preserves_raw_separately():
    pair = normalize_pair("தமிழ், மொழி.", "தமிழ் மொழி")
    assert pair.raw_reference == "தமிழ், மொழி."
    assert pair.raw_prediction == "தமிழ் மொழி"
    assert pair.norm_reference == "தமிழ் மொழி"
    assert pair.norm_prediction == "தமிழ் மொழி"


def test_diagnostic_flags():
    assert has_latin_script("Whisper தமிழ்") is True
    assert has_latin_script("தமிழ்") is False
    assert has_digits("ஆண்டு 2026") is True
    assert has_digits("ஆண்டு ௨௦௨௬") is True
    assert has_digits("ஆண்டு") is False

    assert detect_repetition_hallucination("ஆம் ஆம் ஆம் ஆம்") is True
    assert detect_repetition_hallucination("இது ஒரு நல்ல நாள்") is False
