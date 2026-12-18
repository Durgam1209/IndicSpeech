"""Dataset loading, preprocessing, noise injection, and speaker-split auditing."""

from indicspeech.data.loader import (
    GatedDatasetAuthError,
    load_fleurs_tamil,
    load_kathbath_hf,
    parse_indicsuperb_transcripts_tar,
    resolve_hf_token,
    stream_extract_language_from_tar_url,
)
from indicspeech.data.noise import add_deterministic_noise
from indicspeech.data.preprocessing import (
    compute_duration_seconds,
    is_valid_duration,
    prepare_whisper_sample,
    resample_to_mono_16k,
)
from indicspeech.data.splits import (
    SpeakerAuditReport,
    TranscriptOverlapReport,
    audit_speaker_disjointness,
    build_nested_speaker_stratified_subsets,
    check_transcript_overlap,
    extract_speaker_from_filename,
    load_manifest_jsonl,
    write_manifest_jsonl,
)

__all__ = [
    "GatedDatasetAuthError",
    "SpeakerAuditReport",
    "TranscriptOverlapReport",
    "add_deterministic_noise",
    "audit_speaker_disjointness",
    "build_nested_speaker_stratified_subsets",
    "check_transcript_overlap",
    "compute_duration_seconds",
    "extract_speaker_from_filename",
    "is_valid_duration",
    "load_fleurs_tamil",
    "load_kathbath_hf",
    "load_manifest_jsonl",
    "parse_indicsuperb_transcripts_tar",
    "prepare_whisper_sample",
    "resample_to_mono_16k",
    "resolve_hf_token",
    "stream_extract_language_from_tar_url",
    "write_manifest_jsonl",
]
