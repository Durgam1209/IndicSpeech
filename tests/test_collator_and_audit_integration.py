"""Integration tests for DataCollator shapes, tar parsing, and audit pipeline."""

import io
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch

from indicspeech.data.loader import parse_indicsuperb_transcripts_tar
from indicspeech.data.preprocessing import prepare_whisper_sample
from indicspeech.modeling.collator import DataCollatorSpeechSeq2SeqWithPadding


class _MockFeatureExtractor:
    def __call__(self, audio, sampling_rate=16000, return_tensors="np"):
        class _Out:
            input_features = np.zeros((1, 80, 3000), dtype=np.float32)

        return _Out()

    def pad(self, features, return_tensors="pt"):
        arr = np.stack([f["input_features"] for f in features], axis=0)
        return {"input_features": torch.from_numpy(arr)}


class _MockTokenizer:
    pad_token_id = 50257

    def __call__(self, text, truncation=False):
        class _Out:
            input_ids = [50258, 50287, 50359, 50363] + [100 + i for i in range(len(text.split()))] + [50257]

        return _Out()

    def pad(self, features, return_tensors="pt"):
        max_len = max(len(f["input_ids"]) for f in features)
        ids = []
        masks = []
        for f in features:
            seq = list(f["input_ids"])
            pad_len = max_len - len(seq)
            ids.append(seq + [self.pad_token_id] * pad_len)
            masks.append([1] * len(seq) + [0] * pad_len)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }


class _MockProcessor:
    feature_extractor = _MockFeatureExtractor()
    tokenizer = _MockTokenizer()


def test_collator_shapes_and_label_masking():
    proc = _MockProcessor()
    s1 = prepare_whisper_sample(
        np.zeros(16000, dtype=np.float32), 16000, "தமிழ்", proc.feature_extractor, proc.tokenizer
    )
    s2 = prepare_whisper_sample(
        np.zeros(16000, dtype=np.float32), 16000, "தமிழ் மொழி இனிது", proc.feature_extractor, proc.tokenizer
    )
    collator = DataCollatorSpeechSeq2SeqWithPadding(processor=proc, decoder_start_token_id=50258)
    batch = collator([s1, s2])

    assert batch["input_features"].shape == (2, 80, 3000)
    assert batch["labels"].shape[0] == 2
    # Leading decoder_start_token_id stripped; shorter sample padded with -100
    assert (batch["labels"][0, -2:] == -100).all()


def test_end_to_end_tar_audit_integration(tmp_path: Path):
    # Import audit helper from scripts/ via path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from audit_datasets import audit_from_records

    tar_path = tmp_path / "mock_transcripts.tar"
    files = {
        "kb_data_clean_m4a/tamil/train/transcription_n2w.txt": (
            "1001-10-m.m4a\tதமிழ் மொழி இனிது\n"
            "1002-10-m.m4a\tகாலை வணக்கம்\n"
            "1003-11-f.m4a\tஇன்று நல்ல நாள்\n"
        ),
        "kb_data_clean_m4a/tamil/valid/transcription_n2w.txt": (
            "1004-10-m.m4a\tநன்றி வணக்கம்\n"
        ),
        "kb_data_clean_m4a/tamil/test_known/transcription_n2w.txt": (
            "1005-10-m.m4a\tமழை பெய்கிறது\n"
        ),
        "kb_data_clean_m4a/tamil/test/transcription_n2w.txt": (
            "1006-99-f.m4a\tபுதிய புத்தகம்\n"
        ),
    }
    with tarfile.open(tar_path, "w") as tf:
        for name, content in files.items():
            data = content.encode("utf-8")
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

    splits = parse_indicsuperb_transcripts_tar(tar_path, language="tamil")
    report = audit_from_records(
        splits["train"],
        splits["valid"],
        splits["test_known"],
        splits["test_unknown"],
        ["புதிய அறிவியல் செய்தி"],
        noisy_known_records=splits["test_known"],
        noisy_unknown_records=splits["test_unknown"],
        output_dir=tmp_path / "audit_out",
    )
    assert report["speaker_audits"]["train_vs_test_unknown"]["is_disjoint"] is True
    assert report["speaker_audits"]["train_vs_noisy_test_unknown"]["is_disjoint"] is True
    assert report["speaker_audits"]["train_vs_test_known"]["is_disjoint"] is False
    assert (tmp_path / "audit_out" / "manifests" / "kathbath_train_10pct.jsonl").exists()


def test_find_latest_checkpoint_resume_order(tmp_path: Path):
    from indicspeech.modeling.whisper_factory import find_latest_checkpoint

    assert find_latest_checkpoint(tmp_path) is None
    (tmp_path / "checkpoint-50").mkdir()
    (tmp_path / "checkpoint-200").mkdir()
    (tmp_path / "checkpoint-100").mkdir()
    latest = find_latest_checkpoint(tmp_path)
    assert latest is not None and latest.endswith("checkpoint-200")
