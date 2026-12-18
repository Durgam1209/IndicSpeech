"""Tamil normalization and text diagnostics."""

from indicspeech.text.tamil_normalizer import (
    NormalizedTextPair,
    detect_repetition_hallucination,
    has_digits,
    has_latin_script,
    normalize_pair,
    normalize_tamil_text,
)

__all__ = [
    "NormalizedTextPair",
    "detect_repetition_hallucination",
    "has_digits",
    "has_latin_script",
    "normalize_pair",
    "normalize_tamil_text",
]
