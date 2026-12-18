"""Tamil Unicode normalization and diagnostic utilities for IndicSpeech.

Design principles (aligned with Phase 1 evaluation protocol):
1. Always store raw and normalized text separately.
2. Apply Unicode NFC canonicalization so equivalent multi-codepoint Tamil
   sequences (e.g., U+0B92 U+0BD7 vs. U+0B94) map identically.
3. Remove invisible zero-width control characters and punctuation (replacing
   punctuation with spaces so adjacent words do not merge).
4. Never collapse Tamil geminate consonants (e.g., க்க, ப்ப), vowel lengths,
   Grantha letters (ஜ, ஷ, ஸ, ஹ), or colloquial vs. literary forms.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Invisible zero-width & soft-hyphen control characters
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")

# Punctuation to strip (replaced with space to avoid accidental token concatenation)
# Covers ASCII punctuation, typographic quotes/dashes, Devanagari danda/double danda.
_PUNCT_RE = re.compile(
    r"[.,!?;:\"'`~@#$%^&*()\[\]{}<>/\\|_+=–—…“”‘’«»।॥\-]"
)

_WHITESPACE_RE = re.compile(r"\s+")
_LATIN_RE = re.compile(r"[A-Za-z]")
_DIGIT_RE = re.compile(r"[0-9\u0be6-\u0bef]")


@dataclass(frozen=True)
class NormalizedTextPair:
    """Stores raw and normalized reference/prediction texts side-by-side."""

    raw_reference: str
    raw_prediction: str
    norm_reference: str
    norm_prediction: str


def normalize_tamil_text(
    text: str,
    *,
    strip_punctuation: bool = True,
    strip_zero_width: bool = True,
    lowercase_latin: bool = True,
) -> str:
    """Normalize Tamil text deterministically without erasing linguistic contrasts.

    Args:
        text: Input raw transcription or prediction.
        strip_punctuation: Whether to replace punctuation with spaces.
        strip_zero_width: Whether to remove zero-width joiners/spaces and BOM.
        lowercase_latin: Whether to lowercase incidental Latin characters
            (has no effect on Tamil Unicode block U+0B80..U+0BFF).

    Returns:
        Normalized Unicode NFC string with single-space word boundaries.
    """
    if text is None:
        return ""

    out = unicodedata.normalize("NFC", str(text))

    if strip_zero_width:
        out = _ZERO_WIDTH_RE.sub("", out)

    if strip_punctuation:
        out = _PUNCT_RE.sub(" ", out)

    if lowercase_latin:
        out = out.lower()

    out = _WHITESPACE_RE.sub(" ", out).strip()
    return out


def normalize_pair(reference: str, prediction: str) -> NormalizedTextPair:
    """Return a dual raw/normalized container for evaluation logging."""
    raw_ref = "" if reference is None else str(reference)
    raw_pred = "" if prediction is None else str(prediction)
    return NormalizedTextPair(
        raw_reference=raw_ref,
        raw_prediction=raw_pred,
        norm_reference=normalize_tamil_text(raw_ref),
        norm_prediction=normalize_tamil_text(raw_pred),
    )


def has_latin_script(text: str) -> bool:
    """Return True if text contains ASCII Latin letters (code-switching flag)."""
    return bool(_LATIN_RE.search(text or ""))


def has_digits(text: str) -> bool:
    """Return True if text contains ASCII or Tamil numerals."""
    return bool(_DIGIT_RE.search(text or ""))


def detect_repetition_hallucination(
    text: str, *, min_ngram: int = 3, min_repeats: int = 4
) -> bool:
    """Flag potential Whisper autoregressive decoding repetition loops.

    Checks both repeated n-grams (length >= min_ngram appearing >= min_repeats
    times consecutively or in total) and excessive single-token repetition.
    """
    norm = normalize_tamil_text(text)
    if not norm:
        return False
    tokens = norm.split()
    if len(tokens) < min_repeats:
        return False

    # Check consecutive identical tokens (e.g., "ஆம் ஆம் ஆம் ஆம்")
    run = 1
    for i in range(1, len(tokens)):
        if tokens[i] == tokens[i - 1]:
            run += 1
            if run >= min_repeats:
                return True
        else:
            run = 1

    # Check repeated n-grams
    if len(tokens) >= min_ngram * min_repeats:
        counts: dict[tuple[str, ...], int] = {}
        for i in range(len(tokens) - min_ngram + 1):
            gram = tuple(tokens[i : i + min_ngram])
            counts[gram] = counts.get(gram, 0) + 1
            if counts[gram] >= min_repeats:
                return True

    return False
