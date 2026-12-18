"""Unit tests for WER, CER, dual raw/norm scoring, and paired bootstrap CIs."""

from indicspeech.evaluation.metrics import (
    compute_wer_and_cer,
    evaluate_predictions,
    paired_bootstrap_ci,
)


def test_wer_and_cer_exact_values():
    refs = ["தமிழ் மொழி இனிமை"]
    preds = ["தமிழ் மொழி இனிது"]
    wer, cer = compute_wer_and_cer(refs, preds)
    # 1 word substitution out of 3 words = 33.3333%
    assert abs(wer - (100.0 / 3.0)) < 1e-4
    # Character edits: இனிமை -> இனிது (last 2 chars மை -> து) out of 16 chars
    assert 0.0 < cer < wer


def test_evaluate_predictions_separates_raw_and_normalized():
    refs = ["வணக்கம், தமிழ்!", "நன்றி."]
    preds = ["வணக்கம் தமிழ்", "நன்றி"]
    summary = evaluate_predictions(refs, preds)
    assert summary.wer_norm == 0.0
    assert summary.cer_norm == 0.0
    assert summary.wer_raw > 0.0


def test_paired_bootstrap_ci_returns_expected_bounds():
    refs = ["அம்மா அப்பா தம்பி", "தமிழ் நாடு சென்னை", "காலை வணக்கம் நண்பா"] * 10
    preds_better = list(refs)
    preds_worse = ["அம்மா தம்பி தம்பி", "தமிழ் சென்னை சென்னை", "காலை நன்றி நண்பா"] * 10

    res = paired_bootstrap_ci(refs, preds_better, preds_worse, metric="wer", n_resamples=200, seed=42)
    assert res["point_a"] == 0.0
    assert res["point_b"] > 20.0
    assert res["diff_a_minus_b"] < 0.0
    assert res["diff_ci_high"] < 0.0
