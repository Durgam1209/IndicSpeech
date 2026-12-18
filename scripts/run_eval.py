"""Unified CLI for Phase 3 evaluation (E1, E5, E6, and paired model comparison)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from indicspeech.data.loader import (
    iter_indicsuperb_audio_split,
    load_fleurs_tamil,
    load_kathbath_hf,
)
from indicspeech.evaluation.error_analysis import (
    compare_prediction_files,
    compute_generalization_gaps,
    load_prediction_jsonl,
    stratify_predictions,
)
from indicspeech.evaluation.evaluator import evaluate_asr_dataset
from indicspeech.modeling.whisper_factory import load_whisper_model, load_whisper_processor


def load_eval_model_and_processor(
    *,
    base_model: str = "openai/whisper-small",
    checkpoint: str | None = None,
    adapter_dir: str | None = None,
    merge_lora: bool = False,
    language: str = "tamil",
    task: str = "transcribe",
) -> tuple[Any, Any]:
    """Load zero-shot, full fine-tuned, or LoRA-adapted Whisper model for eval."""
    model_path = checkpoint or base_model
    processor = load_whisper_processor(base_model, language=language, task=task)
    model = load_whisper_model(
        model_path,
        language=language,
        task=task,
        gradient_checkpointing=False,
        use_lora=False,
    )
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_dir)
        if merge_lora:
            model = model.merge_and_unload()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    return model, processor


def main() -> None:
    parser = argparse.ArgumentParser(description="IndicSpeech Evaluation & Comparison CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    # Subcommand 1: Evaluate a checkpoint on FLEURS / Kathbath HF / IndicSUPERB tars
    ev = sub.add_parser("eval", help="Evaluate model on a target split (+ optional SNR sweep)")
    ev.add_argument("--exp-name", required=True, help="e.g., e1_zeroshot, e2_lora, e3_full_ft")
    ev.add_argument("--dataset", choices=["fleurs", "kathbath_hf", "indicsuperb"], required=True)
    ev.add_argument("--split", default="test", help="fleurs: test/validation; kathbath_hf: valid; indicsuperb: test_known/test_unknown/valid")
    ev.add_argument("--transcript-tar", type=Path, default=None)
    ev.add_argument("--audio-tar", type=Path, default=None)
    ev.add_argument("--base-model", default="openai/whisper-small")
    ev.add_argument("--checkpoint", default=None, help="Full-FT checkpoint dir (omit for zero-shot)")
    ev.add_argument("--adapter-dir", default=None, help="LoRA adapter dir (optional)")
    ev.add_argument("--merge-lora", action="store_true", help="Merge LoRA weights before eval")
    ev.add_argument("--batch-size", type=int, default=16)
    ev.add_argument("--snr-levels", nargs="*", default=["clean"], help="e.g., clean 20 10 5 0")
    ev.add_argument("--max-samples", type=int, default=None)
    ev.add_argument("--cache-dir", default="/tmp/hf_datasets")
    ev.add_argument("--output-dir", type=Path, default=Path("results"))

    # Subcommand 2: Compare two prediction JSONLs with paired bootstrap CIs (RQ2/RQ3)
    cmp = sub.add_parser("compare", help="Run paired bootstrap significance test between two runs")
    cmp.add_argument("--preds-a", type=Path, required=True)
    cmp.add_argument("--preds-b", type=Path, required=True)
    cmp.add_argument("--output-json", type=Path, required=True)
    cmp.add_argument("--n-resamples", type=int, default=1000)
    cmp.add_argument("--seed", type=int, default=42)

    # Subcommand 3: Summarize speaker/noise gaps from existing metrics JSONs (E5/E6)
    gap = sub.add_parser("gaps", help="Compute speaker (E6) and noise (E5) generalization gaps")
    gap.add_argument("--known-metrics", type=Path, required=True)
    gap.add_argument("--unknown-metrics", type=Path, required=True)
    gap.add_argument("--clean-metrics", type=Path, default=None)
    gap.add_argument("--noisy-metrics", type=Path, default=None)
    gap.add_argument("--output-json", type=Path, required=True)

    args = parser.parse_args()

    if args.command == "compare":
        res = compare_prediction_files(
            args.preds_a, args.preds_b, n_resamples=args.n_resamples, seed=args.seed
        )
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
        return

    if args.command == "gaps":
        known = json.loads(args.known_metrics.read_text(encoding="utf-8"))
        unknown = json.loads(args.unknown_metrics.read_text(encoding="utf-8"))
        clean = json.loads(args.clean_metrics.read_text(encoding="utf-8")) if args.clean_metrics else None
        noisy = json.loads(args.noisy_metrics.read_text(encoding="utf-8")) if args.noisy_metrics else None
        res = compute_generalization_gaps(known, unknown, clean, noisy)
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
        return

    # Execute `eval`
    model, processor = load_eval_model_and_processor(
        base_model=args.base_model,
        checkpoint=args.checkpoint,
        adapter_dir=args.adapter_dir,
        merge_lora=args.merge_lora,
    )

    exp_dir = args.output_dir / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    all_summaries: dict[str, Any] = {}

    for snr_raw in args.snr_levels:
        snr_db = None if str(snr_raw).lower() in ("clean", "none") else float(snr_raw)
        snr_tag = "clean" if snr_db is None else f"snr{int(snr_db)}db"

        if args.dataset == "fleurs":
            records = load_fleurs_tamil(split=args.split, streaming=True, cache_dir=args.cache_dir)
        elif args.dataset == "kathbath_hf":
            records = load_kathbath_hf(split=args.split, streaming=True, cache_dir=args.cache_dir)
        else:
            if args.transcript_tar is None or args.audio_tar is None:
                raise SystemExit("--transcript-tar and --audio-tar are required for dataset=indicsuperb")
            records = iter_indicsuperb_audio_split(
                args.transcript_tar, args.audio_tar, split=args.split, language="tamil"
            )

        tag = f"{args.dataset}_{args.split}_{snr_tag}"
        pred_jsonl = exp_dir / f"{tag}_predictions.jsonl"
        summary = evaluate_asr_dataset(
            model,
            processor,
            records,
            output_jsonl=pred_jsonl,
            batch_size=args.batch_size,
            snr_db=snr_db,
            max_samples=args.max_samples,
        )
        stratified = stratify_predictions(load_prediction_jsonl(pred_jsonl))
        summary["stratified"] = stratified
        (exp_dir / f"{tag}_metrics.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        all_summaries[tag] = summary
        print(f"[{args.exp_name} | {tag}] WER={summary['wer_norm']}% CER={summary['cer_norm']}% RTF={summary['rtf']}")

    (exp_dir / "summary.json").write_text(
        json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
