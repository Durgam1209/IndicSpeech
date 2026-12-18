"""Evaluation metrics and statistical comparison utilities."""

from indicspeech.evaluation.error_analysis import (
    compare_prediction_files,
    compute_generalization_gaps,
    load_prediction_jsonl,
    stratify_predictions,
)
from indicspeech.evaluation.evaluator import evaluate_asr_dataset
from indicspeech.evaluation.metrics import (
    EvaluationSummary,
    compute_wer_and_cer,
    compute_wer_cer_counts,
    evaluate_predictions,
    paired_bootstrap_ci,
)

__all__ = [
    "EvaluationSummary",
    "compare_prediction_files",
    "compute_generalization_gaps",
    "compute_wer_and_cer",
    "compute_wer_cer_counts",
    "evaluate_asr_dataset",
    "evaluate_predictions",
    "load_prediction_jsonl",
    "paired_bootstrap_ci",
    "stratify_predictions",
]
