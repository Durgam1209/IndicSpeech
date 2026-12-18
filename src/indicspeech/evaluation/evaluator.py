"""Unified evaluation runner for E1-E7 (greedy decoding, dual raw/norm JSONL, RTF)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch

from indicspeech.data.noise import add_deterministic_noise
from indicspeech.data.preprocessing import compute_duration_seconds, resample_to_mono_16k
from indicspeech.evaluation.metrics import EvaluationSummary, evaluate_predictions
from indicspeech.text.tamil_normalizer import (
    detect_repetition_hallucination,
    normalize_pair,
)


def evaluate_asr_dataset(
    model: Any,
    processor: Any,
    records: Iterable[dict[str, Any]],
    *,
    output_jsonl: str | Path,
    batch_size: int = 16,
    max_new_tokens: int = 225,
    num_beams: int = 1,
    language: str = "tamil",
    task: str = "transcribe",
    snr_db: float | None = None,
    noise_type: str = "pink",
    noise_seed: int = 42,
    device: str | None = None,
    use_fp16: bool = True,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Run batched Whisper generation on an iterable of audio/text records.

    Each input record must expose:
      - `audio`: dict with `array` and `sampling_rate` (or `audio_filepath` dict)
      - `text` (or `transcription`)
      - optional `id`/`fname`, `speaker_id`, `gender`

    Writes per-utterance JSONL storing raw and normalized texts separately, and
    returns a summary dict with corpus metrics and Real-Time Factor (RTF).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model.eval()
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    buffer: list[dict[str, Any]] = []
    all_refs: list[str] = []
    all_preds: list[str] = []
    total_audio_sec = 0.0
    total_decode_sec = 0.0

    def _flush_batch(
        items: list[dict[str, Any]], fh: Any
    ) -> tuple[float, list[str], list[str]]:
        arrays = [it["mono_16k"] for it in items]
        feats = processor.feature_extractor(
            arrays, sampling_rate=16000, return_tensors="pt"
        ).input_features.to(device)

        t0 = time.perf_counter()
        with torch.no_grad():
            if device.startswith("cuda") and use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    gen_ids = model.generate(
                        input_features=feats,
                        language=language,
                        task=task,
                        num_beams=num_beams,
                        max_new_tokens=max_new_tokens,
                    )
            else:
                gen_ids = model.generate(
                    input_features=feats,
                    language=language,
                    task=task,
                    num_beams=num_beams,
                    max_new_tokens=max_new_tokens,
                )
            if device.startswith("cuda"):
                torch.cuda.synchronize()
        batch_decode_sec = time.perf_counter() - t0

        preds = processor.batch_decode(gen_ids, skip_special_tokens=True)
        b_refs: list[str] = []
        b_preds: list[str] = []
        for it, pred in zip(items, preds):
            pair = normalize_pair(it["raw_ref"], pred)
            row = {
                "id": it["id"],
                "speaker_id": it["speaker_id"],
                "gender": it["gender"],
                "duration_sec": round(it["duration_sec"], 4),
                "snr_db": snr_db,
                "raw_reference": pair.raw_reference,
                "raw_prediction": pair.raw_prediction,
                "norm_reference": pair.norm_reference,
                "norm_prediction": pair.norm_prediction,
                "hallucination_flag": detect_repetition_hallucination(pair.raw_prediction),
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            b_refs.append(pair.raw_reference)
            b_preds.append(pair.raw_prediction)
        return batch_decode_sec, b_refs, b_preds

    with out_path.open("w", encoding="utf-8") as fh:
        for idx, rec in enumerate(records):
            if max_samples is not None and idx >= max_samples:
                break
            audio_obj = rec.get("audio") or rec.get("audio_filepath")
            if audio_obj is None:
                raise KeyError("Record missing 'audio' or 'audio_filepath' field")

            mono_16k = resample_to_mono_16k(
                audio_obj["array"], audio_obj["sampling_rate"], target_sr=16000
            )
            if snr_db is not None:
                mono_16k = add_deterministic_noise(
                    mono_16k, snr_db=snr_db, seed=noise_seed + idx, noise_type=noise_type
                )
            dur = compute_duration_seconds(len(mono_16k), 16000)
            total_audio_sec += dur

            raw_ref = rec.get("text")
            if raw_ref is None:
                raw_ref = rec.get("transcription", "")

            buffer.append(
                {
                    "id": rec.get("fname") or rec.get("id") or str(idx),
                    "speaker_id": rec.get("speaker_id"),
                    "gender": rec.get("gender", "unknown"),
                    "duration_sec": dur,
                    "mono_16k": mono_16k,
                    "raw_ref": str(raw_ref),
                }
            )
            if len(buffer) >= batch_size:
                d_sec, b_r, b_p = _flush_batch(buffer, fh)
                total_decode_sec += d_sec
                all_refs.extend(b_r)
                all_preds.extend(b_p)
                buffer.clear()

        if buffer:
            d_sec, b_r, b_p = _flush_batch(buffer, fh)
            total_decode_sec += d_sec
            all_refs.extend(b_r)
            all_preds.extend(b_p)

    summary: EvaluationSummary = evaluate_predictions(all_refs, all_preds)
    rtf = (total_decode_sec / total_audio_sec) if total_audio_sec > 0 else 0.0
    result = summary.to_dict()
    result.update(
        {
            "total_audio_sec": round(total_audio_sec, 3),
            "total_decode_sec": round(total_decode_sec, 3),
            "rtf": round(rtf, 5),
            "snr_db": snr_db,
            "predictions_path": str(out_path),
        }
    )
    return result
