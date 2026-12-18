"""Unified CLI for Phase 3 training (E2 LoRA, E3 Full FT, E4 Data Efficiency, E7 Ablation)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from indicspeech.training.trainer import run_whisper_training


def main() -> None:
    parser = argparse.ArgumentParser(description="IndicSpeech Whisper-small Training CLI")
    parser.add_argument("--exp-name", required=True, help="Experiment ID (e.g., e2_lora_100pct)")
    parser.add_argument("--method", choices=["lora", "full"], required=True)
    parser.add_argument("--manifest", type=Path, required=True, help="Path to verified speaker-disjoint train manifest JSONL")
    parser.add_argument("--base-config", type=Path, default=Path("configs/base_whisper_small.yaml"))
    parser.add_argument("--method-config", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--hf-cache-dir", default="/tmp/hf_datasets")
    parser.add_argument("--no-streaming", action="store_true", help="Download/cache dataset in --hf-cache-dir instead of streaming")
    parser.add_argument("--max-eval-samples", type=int, default=500)
    parser.add_argument("--resume", default="auto", help="'auto', explicit checkpoint path, or 'none'")
    parser.add_argument("--keep-optimizer", action="store_true", help="Do not delete optimizer.pt after training")

    # Optional overrides for E4 / E7 ablations
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--lora-dropout", type=float, default=None)
    parser.add_argument("--lora-targets", nargs="+", default=None)

    args = parser.parse_args()

    overrides = {
        "seed": args.seed,
        "learning_rate": args.lr,
        "num_train_epochs": args.epochs,
        "max_steps": args.max_steps,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": args.lora_targets,
    }

    resume_arg = None if args.resume.lower() == "none" else args.resume
    stats = run_whisper_training(
        output_dir=args.output_dir / args.exp_name,
        method=args.method,
        manifest_path=args.manifest,
        base_config_path=args.base_config,
        method_config_path=args.method_config,
        hf_cache_dir=args.hf_cache_dir,
        streaming=not args.no_streaming,
        max_eval_samples=args.max_eval_samples,
        overrides=overrides,
        resume_from_checkpoint=resume_arg,
        strip_optimizer_after=not args.keep_optimizer,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
