"""Audio preprocessing and Whisper feature/label preparation utilities."""

from __future__ import annotations

from typing import Any

import librosa
import numpy as np

from indicspeech.text.tamil_normalizer import normalize_tamil_text


def resample_to_mono_16k(
    audio_array: np.ndarray,
    orig_sr: int,
    target_sr: int = 16000,
) -> np.ndarray:
    """Convert waveform to mono float32 at target_sr (16 kHz for Whisper)."""
    arr = np.asarray(audio_array, dtype=np.float32)
    if arr.ndim == 2:
        # Collapse multi-channel audio regardless of (channels, samples) or (samples, channels)
        axis = 0 if arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1] else 1
        arr = np.mean(arr, axis=axis, dtype=np.float32)
    if orig_sr != target_sr:
        arr = librosa.resample(arr, orig_sr=orig_sr, target_sr=target_sr)
    return np.asarray(arr, dtype=np.float32)


def compute_duration_seconds(num_samples: int, sampling_rate: int = 16000) -> float:
    """Return audio duration in seconds."""
    if sampling_rate <= 0:
        raise ValueError(f"sampling_rate must be positive, got {sampling_rate}")
    return float(num_samples) / float(sampling_rate)


def is_valid_duration(
    duration_sec: float,
    min_duration_sec: float = 0.3,
    max_duration_sec: float = 30.0,
) -> bool:
    """Check whether clip duration falls within Whisper's 30s context window."""
    return min_duration_sec <= duration_sec <= max_duration_sec


def prepare_whisper_sample(
    audio_array: np.ndarray,
    sampling_rate: int,
    text: str,
    feature_extractor: Any,
    tokenizer: Any,
    *,
    target_sr: int = 16000,
    max_label_tokens: int = 448,
    normalize_target: bool = False,
) -> dict[str, Any]:
    """Prepare a single example for Whisper Seq2Seq training/evaluation.

    Args:
        audio_array: Raw waveform array.
        sampling_rate: Input sampling rate in Hz.
        text: Target transcription.
        feature_extractor: WhisperFeatureExtractor instance.
        tokenizer: WhisperTokenizer configured for Tamil transcribe.
        target_sr: Target sampling rate (16000 Hz).
        max_label_tokens: Maximum decoder sequence length (448 for Whisper).
        normalize_target: Whether to apply Tamil NFC normalization before tokenizing.

    Returns:
        Dict with `input_features` (80, 3000), `labels`, `raw_text`,
        `norm_text`, `duration_sec`, and `exceeded_max_tokens`.
    """
    mono_16k = resample_to_mono_16k(audio_array, sampling_rate, target_sr=target_sr)
    duration_sec = compute_duration_seconds(len(mono_16k), target_sr)

    features = feature_extractor(
        mono_16k, sampling_rate=target_sr, return_tensors="np"
    ).input_features[0]

    raw_text = "" if text is None else str(text)
    norm_text = normalize_tamil_text(raw_text)
    target_str = norm_text if normalize_target else raw_text

    token_ids = tokenizer(target_str, truncation=False).input_ids
    exceeded = len(token_ids) > max_label_tokens
    if exceeded:
        token_ids = token_ids[:max_label_tokens]

    return {
        "input_features": features,
        "labels": token_ids,
        "raw_text": raw_text,
        "norm_text": norm_text,
        "duration_sec": duration_sec,
        "label_length": len(token_ids),
        "exceeded_max_tokens": exceeded,
    }
