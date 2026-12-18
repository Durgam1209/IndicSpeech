"""Dataset loading utilities for Kathbath, IndicSUPERB metadata, and FLEURS Tamil."""

from __future__ import annotations

import io
import os
import subprocess
import tarfile
import urllib.request
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset

from indicspeech.data.splits import extract_speaker_from_filename


class GatedDatasetAuthError(RuntimeError):
    """Raised when a gated Hugging Face dataset requires HF_TOKEN or terms approval."""


def resolve_hf_token(token: str | None = None) -> str | None:
    """Resolve Hugging Face token from argument or environment variables."""
    if token:
        return token
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def load_fleurs_tamil(
    split: str = "test",
    *,
    streaming: bool = False,
    cache_dir: str | None = None,
    target_sr: int = 16000,
) -> Any:
    """Load Google FLEURS Tamil (`ta_in`), ungated CC-BY-4.0."""
    ds = load_dataset(
        "google/fleurs",
        "ta_in",
        split=split,
        streaming=streaming,
        cache_dir=cache_dir,
    )
    return ds.cast_column("audio", Audio(sampling_rate=target_sr))


def load_kathbath_hf(
    split: str = "train",
    *,
    streaming: bool = True,
    token: str | None = None,
    cache_dir: str | None = None,
    target_sr: int = 16000,
) -> Any:
    """Load `ai4bharat/Kathbath` (`tamil`) from Hugging Face with auth check.

    Defaults to `streaming=True` so Kaggle sessions do not download 21.41 GB
    into `/kaggle/working` unnecessarily.
    """
    resolved = resolve_hf_token(token)
    try:
        ds = load_dataset(
            "ai4bharat/Kathbath",
            "tamil",
            split=split,
            streaming=streaming,
            token=resolved,
            cache_dir=cache_dir,
        )
    except Exception as exc:
        msg = str(exc)
        if any(k in msg.lower() for k in ("401", "gated", "unauthorized", "token", "access")):
            raise GatedDatasetAuthError(
                "ai4bharat/Kathbath is a gated Hugging Face dataset. "
                "Accept the license terms at https://huggingface.co/datasets/ai4bharat/Kathbath "
                "and set HF_TOKEN in your environment or Kaggle Secrets."
            ) from exc
        raise
    return ds.cast_column("audio_filepath", Audio(sampling_rate=target_sr))


def parse_indicsuperb_transcripts_tar(
    tar_path: str | Path,
    *,
    language: str = "tamil",
) -> dict[str, list[dict[str, Any]]]:
    """Parse Tamil transcripts & speaker IDs from IndicSUPERB `transcripts_n2w.tar`.

    Supports inspection of official `train`, `valid`, `test_known`, and
    `test_unknown` splits without downloading multi-gigabyte audio archives.
    """
    splits: dict[str, list[dict[str, Any]]] = {}
    lang_prefix = f"/{language.lower()}/"

    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            norm_name = "/" + member.name.replace("\\", "/").lstrip("./").lower()
            if lang_prefix not in norm_name or not norm_name.endswith(".txt"):
                continue

            parts = [p for p in norm_name.split("/") if p]
            # Expected: .../<lang>/<split>/<filename>.txt
            raw_split = parts[-2] if len(parts) >= 2 else "unknown"
            # Canonicalize IndicSUPERB 'test' folder as 'test_unknown'
            split_name = "test_unknown" if raw_split in ("test", "test_unknown") else raw_split
            f = tf.extractfile(member)
            if f is None:
                continue
            content = f.read().decode("utf-8", errors="replace").splitlines()
            records = splits.setdefault(split_name, [])
            for line in content:
                line = line.strip()
                if not line:
                    continue
                # Format: "<filename>\t<transcript>" or "<filename> <transcript>"
                if "\t" in line:
                    fname, text = line.split("\t", 1)
                else:
                    parts_line = line.split(maxsplit=1)
                    fname = parts_line[0]
                    text = parts_line[1] if len(parts_line) > 1 else ""
                spk_id, gender = extract_speaker_from_filename(fname)
                records.append(
                    {
                        "fname": fname.strip(),
                        "speaker_id": spk_id,
                        "gender": gender,
                        "text": text.strip(),
                        "split": split_name,
                        "source": Path(tar_path).name,
                    }
                )
    return splits


def decode_audio_bytes_or_file(
    source: str | Path | bytes,
    *,
    filename_hint: str = "",
    target_sr: int = 16000,
) -> tuple[np.ndarray, int]:
    """Decode WAV/FLAC via soundfile, falling back to ffmpeg for M4A/AAC."""
    ext = Path(filename_hint or (source if isinstance(source, (str, Path)) else "")).suffix.lower()
    if ext in (".wav", ".flac", ".ogg", ""):
        try:
            src = io.BytesIO(source) if isinstance(source, bytes) else str(source)
            arr, sr = sf.read(src, dtype="float32")
            return np.asarray(arr, dtype=np.float32), int(sr)
        except Exception:
            if ext in (".wav", ".flac", ".ogg"):
                raise

    # Use ffmpeg pipe for .m4a / AAC / compressed IndicSUPERB audio
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "pipe:0" if isinstance(source, bytes) else str(source),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "pipe:1",
    ]
    proc = subprocess.run(
        cmd,
        input=source if isinstance(source, bytes) else None,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed decoding {filename_hint or source}: "
            f"{proc.stderr.decode('utf-8', errors='replace')}"
        )
    arr = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    return arr, target_sr


def iter_indicsuperb_audio_split(
    transcript_tar: str | Path,
    audio_source: str | Path,
    *,
    split: str = "test_unknown",
    language: str = "tamil",
    target_sr: int = 16000,
) -> Iterator[dict[str, Any]]:
    """Stream paired (audio, transcript, speaker_id, gender) from a tar OR extracted dir.

    Matches audio files by filename stem against the parsed `transcription_n2w.txt`
    records for `split` (`valid`, `test_known`, `test_unknown`).
    """
    all_splits = parse_indicsuperb_transcripts_tar(transcript_tar, language=language)
    canonical = "test_unknown" if split in ("test", "test_unknown") else split
    records = all_splits.get(canonical, [])
    if not records:
        raise KeyError(
            f"Split {canonical!r} not found for {language!r} in {transcript_tar}. "
            f"Available: {sorted(all_splits.keys())}"
        )

    by_stem: dict[str, dict[str, Any]] = {
        Path(r["fname"].replace("\\", "/")).stem: r for r in records
    }
    lang_token = f"/{language.lower()}/"
    src_path = Path(audio_source)

    if src_path.is_dir():
        for file_path in sorted(src_path.rglob("*")):
            if not file_path.is_file():
                continue
            stem = file_path.stem
            meta = by_stem.get(stem)
            if meta is None:
                continue
            arr, sr = decode_audio_bytes_or_file(
                file_path, filename_hint=file_path.name, target_sr=target_sr
            )
            yield {
                "fname": meta["fname"],
                "speaker_id": meta["speaker_id"],
                "gender": meta["gender"],
                "text": meta["text"],
                "split": canonical,
                "audio": {"array": arr, "sampling_rate": sr},
            }
        return

    with tarfile.open(src_path, "r:*") as tf:
        for member in tf:
            if not member.isfile():
                continue
            norm = "/" + member.name.replace("\\", "/").lstrip("./").lower()
            if lang_token not in norm:
                continue
            stem = Path(norm).stem
            meta = by_stem.get(stem)
            if meta is None:
                continue
            f = tf.extractfile(member)
            if f is None:
                continue
            raw_bytes = f.read()
            arr, sr = decode_audio_bytes_or_file(
                raw_bytes, filename_hint=member.name, target_sr=target_sr
            )
            yield {
                "fname": meta["fname"],
                "speaker_id": meta["speaker_id"],
                "gender": meta["gender"],
                "text": meta["text"],
                "split": canonical,
                "audio": {"array": arr, "sampling_rate": sr},
            }


def stream_extract_language_from_tar_url(
    url: str,
    dest_dir: str | Path,
    *,
    language: str = "tamil",
    timeout_sec: int = 120,
) -> Path:
    """Stream an IndicSUPERB audio tar over HTTP and write ONLY `language` files to disk.

    Avoids saving multi-gigabyte 12-language `.tar` files to `/tmp`.
    """
    out_root = Path(dest_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    lang_token = f"/{language.lower()}/"
    extracted = 0

    class _ProgressReader:
        def __init__(self, raw_stream: Any, total_bytes: int | None) -> None:
            self.raw = raw_stream
            self.total = total_bytes
            self.read_bytes = 0
            self.next_log = 50 * 1024 * 1024

        def read(self, size: int = -1) -> bytes:
            chunk = self.raw.read(size)
            self.read_bytes += len(chunk)
            if self.read_bytes >= self.next_log:
                mb = self.read_bytes / (1024 * 1024)
                if self.total:
                    tot_mb = self.total / (1024 * 1024)
                    print(f"  streamed {mb:.0f} / {tot_mb:.0f} MB (extracted {extracted} {language} clips)")
                else:
                    print(f"  streamed {mb:.0f} MB (extracted {extracted} {language} clips)")
                self.next_log += 50 * 1024 * 1024
            return chunk

    req = urllib.request.Request(url, headers={"User-Agent": "IndicSpeech/0.2"})
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        cl = resp.headers.get("Content-Length")
        total = int(cl) if cl and cl.isdigit() else None
        reader = _ProgressReader(resp, total)
        with tarfile.open(fileobj=reader, mode="r|*") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                norm = "/" + member.name.replace("\\", "/").lstrip("./").lower()
                if lang_token not in norm:
                    continue
                f = tf.extractfile(member)
                if f is None:
                    continue
                rel = Path(member.name.replace("\\", "/").lstrip("./"))
                target = out_root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("wb") as out_f:
                    out_f.write(f.read())
                extracted += 1

    print(f"Finished {url}: extracted {extracted} {language} files into {out_root}")
    return out_root
