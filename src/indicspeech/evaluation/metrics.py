"""ASR evaluation metrics (WER, CER), dual raw/norm scoring, and paired bootstrap CIs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Sequence

import numpy as np

from indicspeech.text.tamil_normalizer import (
    detect_repetition_hallucination,
    has_digits,
    has_latin_script,
    normalize_pair,
)


def _edit_distance(ref_seq: Sequence[str], hyp_seq: Sequence[str]) -> int:
    """Compute Levenshtein minimum edit distance between two token sequences."""
    n, m = len(ref_seq), len(hyp_seq)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ri = ref_seq[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp_seq[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[m]


def compute_wer_cer_counts(
    references: Sequence[str],
    predictions: Sequence[str],
) -> tuple[int, int, int, int]:
    """Return total (word_edits, ref_words, char_edits, ref_chars) across utterances."""
    if len(references) != len(predictions):
        raise ValueError("references and predictions must have identical lengths")
    w_edits = 0
    w_total = 0
    c_edits = 0
    c_total = 0
    for ref, pred in zip(references, predictions):
        ref_words = ref.split()
        pred_words = pred.split()
        w_edits += _edit_distance(ref_words, pred_words)
        w_total += len(ref_words)

        ref_chars = list(ref)
        pred_chars = list(pred)
        c_edits += _edit_distance(ref_chars, pred_chars)
        c_total += len(ref_chars)
    return w_edits, w_total, c_edits, c_total


def compute_wer_and_cer(
    references: Sequence[str],
    predictions: Sequence[str],
) -> tuple[float, float]:
    """Compute corpus-level WER (%) and CER (%)."""
    w_edits, w_total, c_edits, c_total = compute_wer_cer_counts(references, predictions)
    wer = (100.0 * w_edits / w_total) if w_total > 0 else 0.0
    cer = (100.0 * c_edits / c_total) if c_total > 0 else 0.0
    return wer, cer


@dataclass(frozen=True)
class EvaluationSummary:
    """Comprehensive evaluation summary preserving raw and normalized metrics."""

    num_utterances: int
    wer_norm: float
    cer_norm: float
    wer_raw: float
    cer_raw: float
    hallucination_rate: float
    latin_code_switch_count: int
    digit_count: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def evaluate_predictions(
    references: Sequence[str],
    predictions: Sequence[str],
) -> EvaluationSummary:
    """Evaluate raw and Tamil-normalized WER/CER plus linguistic diagnostics."""
    if len(references) != len(predictions):
        raise ValueError("references and predictions must have identical lengths")

    pairs = [normalize_pair(r, p) for r, p in zip(references, predictions)]
    raw_refs = [p.raw_reference for p in pairs]
    raw_preds = [p.raw_prediction for p in pairs]
    norm_refs = [p.norm_reference for p in pairs]
    norm_preds = [p.norm_prediction for p in pairs]

    wer_norm, cer_norm = compute_wer_and_cer(norm_refs, norm_preds)
    wer_raw, cer_raw = compute_wer_and_cer(raw_refs, raw_preds)

    n = len(pairs)
    hallucinations = sum(1 for p in raw_preds if detect_repetition_hallucination(p))
    latin_cnt = sum(1 for r in raw_refs if has_latin_script(r))
    digit_cnt = sum(1 for r in raw_refs if has_digits(r))

    return EvaluationSummary(
        num_utterances=n,
        wer_norm=round(wer_norm, 4),
        cer_norm=round(cer_norm, 4),
        wer_raw=round(wer_raw, 4),
        cer_raw=round(cer_raw, 4),
        hallucination_rate=round((100.0 * hallucinations / n) if n > 0 else 0.0, 4),
        latin_code_switch_count=latin_cnt,
        digit_count=digit_cnt,
    )


def paired_bootstrap_ci(
    references: Sequence[str],
    predictions_a: Sequence[str],
    predictions_b: Sequence[str] | None = None,
    *,
    metric: str = "wer",
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Compute bootstrap CI for model A, and paired difference (A - B) if B given.

    Uses per-utterance edit-distance counts so corpus-level WER/CER is exact
    on every bootstrap resample without re-running dynamic programming.
    """
    n = len(references)
    if n == 0 or len(predictions_a) != n:
        raise ValueError("Non-empty equal-length references and predictions_a required")
    if predictions_b is not None and len(predictions_b) != n:
        raise ValueError("predictions_b length must match references")

    def _utt_counts(preds: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        edits = np.zeros(n, dtype=np.float64)
        totals = np.zeros(n, dtype=np.float64)
        for idx, (r, p) in enumerate(zip(references, preds)):
            pair = normalize_pair(r, p)
            if metric == "wer":
                r_toks = pair.norm_reference.split()
                p_toks = pair.norm_prediction.split()
            elif metric == "cer":
                r_toks = list(pair.norm_reference)
                p_toks = list(pair.norm_prediction)
            else:
                raise ValueError(f"metric must be 'wer' or 'cer', got {metric!r}")
            edits[idx] = _edit_distance(r_toks, p_toks)
            totals[idx] = len(r_toks)
        return edits, totals

    ed_a, tot_a = _utt_counts(predictions_a)
    point_a = 100.0 * ed_a.sum() / tot_a.sum() if tot_a.sum() > 0 else 0.0

    rng = np.random.default_rng(seed)
    alpha = (1.0 - confidence) / 2.0
    samples_a = np.zeros(n_resamples, dtype=np.float64)

    if predictions_b is None:
        for b in range(n_resamples):
            idx = rng.integers(0, n, size=n)
            denom = tot_a[idx].sum()
            samples_a[b] = 100.0 * ed_a[idx].sum() / denom if denom > 0 else 0.0
        lo, hi = np.quantile(samples_a, [alpha, 1.0 - alpha])
        return {
            "point_a": round(float(point_a), 4),
            "ci_low": round(float(lo), 4),
            "ci_high": round(float(hi), 4),
        }

    ed_b, tot_b = _utt_counts(predictions_b)
    point_b = 100.0 * ed_b.sum() / tot_b.sum() if tot_b.sum() > 0 else 0.0
    diffs = np.zeros(n_resamples, dtype=np.float64)

    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        denom = tot_a[idx].sum()
        wa = 100.0 * ed_a[idx].sum() / denom if denom > 0 else 0.0
        wb = 100.0 * ed_b[idx].sum() / denom if denom > 0 else 0.0
        samples_a[b] = wa
        diffs[b] = wa - wb

    lo, hi = np.quantile(diffs, [alpha, 1.0 - alpha])
    # Two-sided empirical bootstrap p-value with Laplace +1 smoothing
    min_tail = min(int(np.sum(diffs <= 0.0)), int(np.sum(diffs >= 0.0)))
    p_val = 2.0 * float(min_tail + 1) / float(n_resamples + 1)
    return {
        "point_a": round(float(point_a), 4),
        "point_b": round(float(point_b), 4),
        "diff_a_minus_b": round(float(point_a - point_b), 4),
        "diff_ci_low": round(float(lo), 4),
        "diff_ci_high": round(float(hi), 4),
        "p_value": round(min(1.0, p_val), 4),
    }
