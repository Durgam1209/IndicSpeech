"""Training utilities, VRAM/throughput callbacks, and Whisper Seq2Seq runner."""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import yaml

try:
    from transformers import TrainerCallback as _TrainerCallback
except ImportError:
    class _TrainerCallback:  # type: ignore[no-redef]
        """Lightweight fallback when transformers is absent in local dev."""


from indicspeech.data.loader import load_kathbath_hf
from indicspeech.data.preprocessing import prepare_whisper_sample
from indicspeech.data.splits import load_manifest_jsonl
from indicspeech.evaluation.metrics import compute_wer_and_cer
from indicspeech.modeling.collator import DataCollatorSpeechSeq2SeqWithPadding
from indicspeech.modeling.whisper_factory import (
    count_parameters,
    find_latest_checkpoint,
    load_whisper_model,
    load_whisper_processor,
)
from indicspeech.text.tamil_normalizer import normalize_tamil_text


class ResourceMonitorCallback(_TrainerCallback):
    """Track wall-clock duration, ms/step, and peak CUDA VRAM during training."""

    def __init__(self) -> None:
        self.start_time: float | None = None
        self.peak_vram_gb: float = 0.0
        self.total_wall_sec: float = 0.0

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.start_time = time.perf_counter()

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if torch.cuda.is_available():
            cur = torch.cuda.max_memory_allocated() / 1e9
            if cur > self.peak_vram_gb:
                self.peak_vram_gb = cur

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if self.start_time is not None:
            self.total_wall_sec = time.perf_counter() - self.start_time
        if torch.cuda.is_available():
            self.peak_vram_gb = max(
                self.peak_vram_gb, torch.cuda.max_memory_allocated() / 1e9
            )


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def cleanup_optimizer_states(checkpoint_dir: str | Path) -> int:
    """Remove bulky optimizer/scheduler files after training completes.

    Returns total bytes freed (critical on Kaggle's 19.5 GB /kaggle/working).
    """
    freed = 0
    root = Path(checkpoint_dir)
    if not root.exists():
        return 0
    for target_name in ("optimizer.pt", "optimizer.bin", "scheduler.pt", "rng_state.pth"):
        for fp in root.rglob(target_name):
            if fp.is_file():
                freed += fp.stat().st_size
                fp.unlink()
    return freed


def compute_streaming_max_steps(
    num_examples: int,
    num_epochs: float,
    per_device_batch_size: int,
    gradient_accumulation_steps: int,
) -> int:
    """Compute deterministic optimizer step budget for IterableDataset runs."""
    eff_bs = max(1, per_device_batch_size * gradient_accumulation_steps)
    steps_per_epoch = max(1, math.ceil(num_examples / eff_bs))
    return max(1, int(math.ceil(steps_per_epoch * num_epochs)))


def build_whisper_compute_metrics(processor: Any):
    """Build Seq2SeqTrainer `compute_metrics` evaluating normalized Tamil WER & CER."""

    def _compute_metrics(pred: Any) -> dict[str, float]:
        pred_ids = pred.predictions
        if isinstance(pred_ids, tuple):
            pred_ids = pred_ids[0]
        label_ids = pred.label_ids.copy()
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

        raw_preds = processor.batch_decode(pred_ids, skip_special_tokens=True)
        raw_refs = processor.batch_decode(label_ids, skip_special_tokens=True)
        norm_preds = [normalize_tamil_text(p) for p in raw_preds]
        norm_refs = [normalize_tamil_text(r) for r in raw_refs]
        wer, cer = compute_wer_and_cer(norm_refs, norm_preds)
        return {"wer": round(wer, 4), "cer": round(cer, 4)}

    return _compute_metrics


def run_whisper_training(
    *,
    output_dir: str | Path,
    method: str,
    manifest_path: str | Path,
    base_config_path: str | Path = "configs/base_whisper_small.yaml",
    method_config_path: str | Path | None = None,
    hf_cache_dir: str | None = "/tmp/hf_datasets",
    streaming: bool = True,
    max_eval_samples: int = 500,
    overrides: dict[str, Any] | None = None,
    resume_from_checkpoint: str | None = "auto",
    strip_optimizer_after: bool = True,
) -> dict[str, Any]:
    """Train `openai/whisper-small` with LoRA (`method='lora'`) or Full FT (`method='full'`).

    Strictly restricts training examples to `fname` stems present in `manifest_path`
    (verified speaker-disjoint from `test_unknown`) and evaluates checkpoint selection
    exclusively on `ai4bharat/Kathbath` `valid`.
    """
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed

    base_cfg = load_yaml_config(base_config_path)
    if method_config_path is None:
        method_config_path = (
            "configs/lora_default.yaml" if method == "lora" else "configs/full_ft_default.yaml"
        )
    m_cfg = load_yaml_config(method_config_path)
    ov = overrides or {}

    seed = int(ov.get("seed", m_cfg.get("seed", base_cfg["data"]["seed"])))
    set_seed(seed)

    train_cfg = dict(m_cfg.get("training", {}))
    for k in (
        "learning_rate",
        "num_train_epochs",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "per_device_eval_batch_size",
        "max_steps",
        "save_steps",
        "eval_steps",
        "logging_steps",
    ):
        if k in ov and ov[k] is not None:
            train_cfg[k] = ov[k]

    lora_cfg = dict(m_cfg.get("lora", {}))
    for k in ("r", "lora_alpha", "lora_dropout", "target_modules"):
        if k in ov and ov[k] is not None:
            lora_cfg[k] = ov[k]

    model_id = base_cfg["model"]["name_or_path"]
    language = base_cfg["model"]["language"]
    task = base_cfg["model"]["task"]
    target_sr = int(base_cfg["audio"]["target_sampling_rate"])

    processor = load_whisper_processor(model_id, language=language, task=task)
    model = load_whisper_model(
        model_id,
        language=language,
        task=task,
        gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
        use_lora=(method == "lora"),
        lora_r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("lora_alpha", 32)),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
        lora_target_modules=tuple(lora_cfg.get("target_modules", ("q_proj", "v_proj"))),
    )
    param_summary = count_parameters(model)

    manifest_rows = load_manifest_jsonl(manifest_path)
    allowed_stems = {Path(r["fname"].replace("\\", "/")).stem for r in manifest_rows}
    if not allowed_stems:
        raise ValueError(f"Empty training manifest: {manifest_path}")

    train_raw = load_kathbath_hf("train", streaming=streaming, cache_dir=hf_cache_dir, target_sr=target_sr)
    valid_raw = load_kathbath_hf("valid", streaming=True, cache_dir=hf_cache_dir, target_sr=target_sr)

    def _keep_manifest(ex: dict[str, Any]) -> bool:
        return Path(str(ex["fname"]).replace("\\", "/")).stem in allowed_stems

    def _prep(ex: dict[str, Any]) -> dict[str, Any]:
        audio = ex["audio_filepath"]
        out = prepare_whisper_sample(
            audio["array"],
            audio["sampling_rate"],
            ex["text"],
            processor.feature_extractor,
            processor.tokenizer,
            target_sr=target_sr,
        )
        return {"input_features": out["input_features"], "labels": out["labels"]}

    train_ds = train_raw.filter(_keep_manifest)
    cols_to_remove = list(getattr(train_raw, "column_names", []) or [])
    if streaming:
        train_ds = train_ds.shuffle(seed=seed, buffer_size=1000).map(
            _prep, remove_columns=cols_to_remove
        )
    else:
        train_ds = train_ds.shuffle(seed=seed).map(
            _prep, remove_columns=cols_to_remove
        )

    # Fixed deterministic validation slice for fast per-epoch WER model selection
    valid_items = []
    for idx, ex in enumerate(valid_raw):
        if idx >= max_eval_samples:
            break
        valid_items.append(_prep(ex))

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bs = int(train_cfg.get("per_device_train_batch_size", 16 if method == "lora" else 8))
    ga = int(train_cfg.get("gradient_accumulation_steps", 2 if method == "lora" else 4))
    epochs = float(train_cfg.get("num_train_epochs", 3))
    max_steps = int(
        train_cfg.get("max_steps")
        or (
            compute_streaming_max_steps(len(allowed_stems), epochs, bs, ga)
            if streaming
            else -1
        )
    )
    eval_steps = int(train_cfg.get("eval_steps", max(100, (max_steps // 6) if max_steps > 0 else 500)))

    use_fp16 = bool(train_cfg.get("fp16", True)) and torch.cuda.is_available()

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=bs,
        gradient_accumulation_steps=ga,
        per_device_eval_batch_size=int(train_cfg.get("per_device_eval_batch_size", 16)),
        learning_rate=float(train_cfg.get("learning_rate", 3e-4 if method == "lora" else 1e-5)),
        lr_scheduler_type=str(train_cfg.get("lr_scheduler_type", "cosine")),
        warmup_ratio=float(train_cfg.get("warmup_ratio", 0.10)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        num_train_epochs=epochs,
        max_steps=max_steps,
        fp16=use_fp16,
        bf16=False,
        gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
        max_grad_norm=float(train_cfg.get("max_grad_norm", 1.0)),
        eval_strategy="steps" if streaming else "epoch",
        eval_steps=eval_steps if streaming else None,
        save_strategy="steps" if streaming else "epoch",
        save_steps=eval_steps if streaming else None,
        logging_steps=int(train_cfg.get("logging_steps", 25)),
        save_total_limit=int(train_cfg.get("save_total_limit", 2 if method == "lora" else 1)),
        load_best_model_at_end=True,
        metric_for_best_model=str(train_cfg.get("metric_for_best_model", "wer")),
        greater_is_better=bool(train_cfg.get("greater_is_better", False)),
        predict_with_generate=True,
        generation_max_length=225,
        remove_unused_columns=False,
        dataloader_num_workers=0 if streaming else int(train_cfg.get("dataloader_num_workers", 2)),
        report_to="none",
        seed=seed,
    )

    collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )
    monitor = ResourceMonitorCallback()

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_ds,
        eval_dataset=valid_items,
        data_collator=collator,
        compute_metrics=build_whisper_compute_metrics(processor),
        processing_class=processor.feature_extractor,
        callbacks=[monitor],
    )

    resolved_resume: str | None = None
    if resume_from_checkpoint == "auto":
        resolved_resume = find_latest_checkpoint(out_dir)
    elif resume_from_checkpoint:
        resolved_resume = resume_from_checkpoint

    train_result = trainer.train(resume_from_checkpoint=resolved_resume)

    final_dir = out_dir / "final_model"
    trainer.save_model(str(final_dir))
    processor.save_pretrained(str(final_dir))

    freed_bytes = cleanup_optimizer_states(out_dir) if strip_optimizer_after else 0
    adapter_or_model_bytes = sum(
        f.stat().st_size for f in final_dir.rglob("*") if f.is_file()
    )

    stats = {
        "method": method,
        "manifest_path": str(manifest_path),
        "manifest_utterances": len(allowed_stems),
        "streaming": streaming,
        "seed": seed,
        "total_params": param_summary.total_params,
        "trainable_params": param_summary.trainable_params,
        "trainable_pct": param_summary.trainable_pct,
        "global_step": trainer.state.global_step,
        "train_loss": round(float(train_result.training_loss), 5),
        "wall_clock_sec": round(monitor.total_wall_sec, 2),
        "sec_per_step": round(
            monitor.total_wall_sec / max(1, trainer.state.global_step), 4
        ),
        "peak_vram_gb": round(monitor.peak_vram_gb, 4),
        "final_artifact_mb": round(adapter_or_model_bytes / (1024 * 1024), 3),
        "freed_optimizer_mb": round(freed_bytes / (1024 * 1024), 3),
        "best_metric_wer": trainer.state.best_metric,
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "final_model_dir": str(final_dir),
    }
    (out_dir / "train_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    return stats
