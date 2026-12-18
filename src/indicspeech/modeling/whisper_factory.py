"""Factory utilities for Whisper-small loading and LoRA configuration."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


def find_latest_checkpoint(output_dir: str | Path) -> str | None:
    """Return path to highest-step `checkpoint-<step>` directory, or None."""
    root = Path(output_dir)
    if not root.exists():
        return None
    ckpts: list[tuple[int, Path]] = []
    for p in root.iterdir():
        if p.is_dir():
            m = re.match(r"^checkpoint-(\d+)$", p.name)
            if m:
                ckpts.append((int(m.group(1)), p))
    if not ckpts:
        return None
    ckpts.sort(key=lambda item: item[0])
    return str(ckpts[-1][1])


@dataclass(frozen=True)
class ParameterSummary:
    """Trainable and total parameter breakdown for a model."""

    total_params: int
    trainable_params: int
    trainable_pct: float


def count_parameters(model: Any) -> ParameterSummary:
    """Count total and trainable parameters using PyTorch `numel()`."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = (100.0 * trainable / total) if total > 0 else 0.0
    return ParameterSummary(
        total_params=total,
        trainable_params=trainable,
        trainable_pct=round(pct, 4),
    )


def load_whisper_processor(
    model_name_or_path: str = "openai/whisper-small",
    *,
    language: str = "tamil",
    task: str = "transcribe",
) -> Any:
    """Load WhisperProcessor configured for Tamil ASR transcription."""
    from transformers import WhisperProcessor

    return WhisperProcessor.from_pretrained(
        model_name_or_path,
        language=language,
        task=task,
    )


def load_whisper_model(
    model_name_or_path: str = "openai/whisper-small",
    *,
    language: str = "tamil",
    task: str = "transcribe",
    gradient_checkpointing: bool = True,
    use_lora: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    lora_target_modules: Sequence[str] = ("q_proj", "v_proj"),
) -> Any:
    """Load `openai/whisper-small` for zero-shot, full FT, or LoRA fine-tuning.

    Ensures `forced_decoder_ids = None` and sets `enable_input_require_grads()`
    whenever LoRA is combined with `gradient_checkpointing=True`.
    """
    from transformers import WhisperForConditionalGeneration

    model = WhisperForConditionalGeneration.from_pretrained(model_name_or_path)
    model.generation_config.language = language
    model.generation_config.task = task
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []

    if gradient_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()

    if use_lora:
        from peft import LoraConfig, get_peft_model

        if gradient_checkpointing:
            # Required so frozen Whisper encoder receives grad signals through checkpointed blocks
            model.enable_input_require_grads()

        # Use task_type=None so PeftModel does not wrap Whisper with SEQ_2_SEQ_LM's
        # text-only `input_ids`/`inputs_embeds` forward signature.
        peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            target_modules=list(lora_target_modules),
            task_type=None,
        )
        model = get_peft_model(model, peft_config)

    return model
