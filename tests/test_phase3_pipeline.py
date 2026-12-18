"""Unit and integration tests for Phase 3 evaluator, error analysis, trainer utils, and tar audio loader."""

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from indicspeech.data.loader import decode_audio_bytes_or_file, iter_indicsuperb_audio_split
from indicspeech.evaluation.error_analysis import (
    compare_prediction_files,
    compute_generalization_gaps,
    load_prediction_jsonl,
    stratify_predictions,
)
from indicspeech.evaluation.evaluator import evaluate_asr_dataset
from indicspeech.training.trainer import (
    cleanup_optimizer_states,
    compute_streaming_max_steps,
    load_yaml_config,
)


class _DummyFE:
    def __call__(self, arrays, sampling_rate=16000, return_tensors="pt"):
        arr = np.zeros((len(arrays), 80, 3000), dtype=np.float32)

        class _Out:
            input_features = torch.from_numpy(arr)

        return _Out()


class _DummyProc:
    feature_extractor = _DummyFE()

    def batch_decode(self, gen_ids, skip_special_tokens=True):
        return ["தமிழ் மொழி" for _ in range(gen_ids.shape[0])]


class _DummyModel:
    def eval(self):
        return self

    def generate(self, input_features, **kwargs):
        bs = input_features.shape[0]
        return torch.ones((bs, 4), dtype=torch.long)


def test_evaluate_asr_dataset_and_stratification(tmp_path: Path):
    records = [
        {
            "fname": "u1-10-m.m4a",
            "speaker_id": "10",
            "gender": "male",
            "text": "தமிழ் மொழி.",
            "audio": {"array": np.zeros(16000, dtype=np.float32), "sampling_rate": 16000},
        },
        {
            "fname": "u2-11-f.m4a",
            "speaker_id": "11",
            "gender": "female",
            "text": "தமிழ் நாடு!",
            "audio": {"array": np.zeros(64000, dtype=np.float32), "sampling_rate": 16000},
        },
    ]
    out_jsonl = tmp_path / "preds.jsonl"
    summary = evaluate_asr_dataset(
        _DummyModel(),
        _DummyProc(),
        records,
        output_jsonl=out_jsonl,
        batch_size=1,
        snr_db=10.0,
        device="cpu",
        use_fp16=False,
    )
    assert summary["num_utterances"] == 2
    assert summary["snr_db"] == 10.0
    assert summary["total_audio_sec"] == 5.0

    rows = load_prediction_jsonl(out_jsonl)
    assert len(rows) == 2
    assert rows[0]["raw_reference"] == "தமிழ் மொழி."
    assert rows[0]["norm_reference"] == "தமிழ் மொழி"

    strat = stratify_predictions(rows)
    assert "male" in strat["by_gender"]
    assert "female" in strat["by_gender"]
    assert "<3s" in strat["by_duration"]
    assert "3-10s" in strat["by_duration"]


def test_compare_prediction_files_and_generalization_gaps(tmp_path: Path):
    pa = tmp_path / "a.jsonl"
    pb = tmp_path / "b.jsonl"
    rows_a = [
        {"id": f"id_{i}", "raw_reference": "தமிழ் மொழி இனிது", "raw_prediction": "தமிழ் மொழி இனிது"}
        for i in range(10)
    ]
    rows_b = [
        {"id": f"id_{i}", "raw_reference": "தமிழ் மொழி இனிது", "raw_prediction": "தமிழ் நாடு பெரிது"}
        for i in range(10)
    ]
    # Reverse order in B to verify ID-based alignment
    pa.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows_a), encoding="utf-8")
    pb.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in reversed(rows_b)), encoding="utf-8")

    cmp = compare_prediction_files(pa, pb, n_resamples=100, seed=42)
    assert cmp["num_paired_utterances"] == 10
    assert cmp["wer_bootstrap"]["diff_a_minus_b"] < 0.0

    gaps = compute_generalization_gaps(
        {"wer_norm": 12.0, "cer_norm": 4.0},
        {"wer_norm": 16.0, "cer_norm": 6.0},
        clean_metrics={"wer_norm": 16.0},
        noisy_metrics={"wer_norm": 24.0},
    )
    assert gaps["speaker_wer_gap"] == 4.0
    assert gaps["noise_wer_abs_gap"] == 8.0
    assert gaps["noise_wer_rel_pct"] == 50.0


def test_trainer_helpers_configs_and_optimizer_cleanup(tmp_path: Path):
    cfg = load_yaml_config(Path(__file__).resolve().parents[1] / "configs" / "lora_default.yaml")
    assert cfg["lora"]["r"] == 16
    assert cfg["training"]["fp16"] is True

    assert compute_streaming_max_steps(95769, 3, 16, 2) == 8979

    ckpt = tmp_path / "checkpoint-100"
    ckpt.mkdir()
    opt = ckpt / "optimizer.pt"
    opt.write_bytes(b"12345678")
    weights = ckpt / "model.safetensors"
    weights.write_bytes(b"abcd")

    freed = cleanup_optimizer_states(tmp_path)
    assert freed == 8
    assert not opt.exists()
    assert weights.exists()


def test_decode_wav_and_iter_indicsuperb_audio_split(tmp_path: Path):
    buf = io.BytesIO()
    wav_data = np.zeros(16000, dtype=np.float32)
    sf.write(buf, wav_data, 16000, format="WAV")
    wav_bytes = buf.getvalue()

    arr, sr = decode_audio_bytes_or_file(wav_bytes, filename_hint="sample.wav", target_sr=16000)
    assert sr == 16000
    assert len(arr) == 16000

    txt_tar = tmp_path / "transcripts.tar"
    aud_tar = tmp_path / "audio.tar"

    with tarfile.open(txt_tar, "w") as tf:
        data = "1001-99-f.wav\tதமிழ்\n".encode("utf-8")
        info = tarfile.TarInfo("kb_data_clean_m4a/tamil/test/transcription_n2w.txt")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))

    with tarfile.open(aud_tar, "w") as af:
        info = tarfile.TarInfo("kb_data_clean_m4a/tamil/test/1001-99-f.wav")
        info.size = len(wav_bytes)
        af.addfile(info, io.BytesIO(wav_bytes))

    items = list(iter_indicsuperb_audio_split(txt_tar, aud_tar, split="test_unknown", language="tamil"))
    assert len(items) == 1
    assert items[0]["speaker_id"] == "99"
    assert items[0]["gender"] == "female"
    assert items[0]["text"] == "தமிழ்"
    assert len(items[0]["audio"]["array"]) == 16000

    # Also verify extracted directory mode
    ext_dir = tmp_path / "extracted_tamil"
    ext_dir.mkdir()
    (ext_dir / "1001-99-f.wav").write_bytes(wav_bytes)
    items_dir = list(iter_indicsuperb_audio_split(txt_tar, ext_dir, split="test_unknown", language="tamil"))
    assert len(items_dir) == 1
    assert items_dir[0]["speaker_id"] == "99"
