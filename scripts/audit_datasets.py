"""Speaker-disjointness and Kathbath-vs-FLEURS lexical overlap audit script.

Run this script before training to verify:
1. Official Kathbath `test_known` and `test_unknown` splits have zero speaker
   overlap between `train` and `test_unknown` (and measure `valid` overlap).
2. Reproducible nested speaker-stratified subsets (10%, 25%, 50%, 100%) can be
   written to JSONL manifests.
3. Exact and 5-gram transcript overlap between Kathbath `train` and FLEURS
   `ta_in` `test` is measured and logged.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from indicspeech.data.loader import (
    load_fleurs_tamil,
    load_kathbath_hf,
    parse_indicsuperb_transcripts_tar,
)
from indicspeech.data.splits import (
    audit_speaker_disjointness,
    build_nested_speaker_stratified_subsets,
    check_transcript_overlap,
    write_manifest_jsonl,
)


def audit_from_records(
    train_records: list[dict[str, Any]],
    valid_records: list[dict[str, Any]],
    test_known_records: list[dict[str, Any]],
    test_unknown_records: list[dict[str, Any]],
    fleurs_test_texts: list[str],
    *,
    noisy_known_records: list[dict[str, Any]] | None = None,
    noisy_unknown_records: list[dict[str, Any]] | None = None,
    output_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all speaker and transcript audits on in-memory metadata records."""
    output_dir.mkdir(parents=True, exist_ok=True)

    train_spks = [r.get("speaker_id") for r in train_records]
    valid_spks = [r.get("speaker_id") for r in valid_records]
    known_spks = [r.get("speaker_id") for r in test_known_records]
    unknown_spks = [r.get("speaker_id") for r in test_unknown_records]

    audit_train_unknown = audit_speaker_disjointness(train_spks, unknown_spks)
    audit_valid_unknown = audit_speaker_disjointness(valid_spks, unknown_spks)
    audit_train_known = audit_speaker_disjointness(train_spks, known_spks)
    audit_train_valid = audit_speaker_disjointness(train_spks, valid_spks)
    audit_valid_known = audit_speaker_disjointness(valid_spks, known_spks)

    if not audit_train_unknown.is_valid_audit or not audit_train_unknown.is_disjoint:
        raise AssertionError(
            f"INVALID OR LEAKED train vs test_unknown audit: {audit_train_unknown.to_dict()}"
        )
    if not audit_valid_unknown.is_valid_audit or not audit_valid_unknown.is_disjoint:
        raise AssertionError(
            f"INVALID OR LEAKED valid vs test_unknown audit: {audit_valid_unknown.to_dict()}"
        )

    noisy_audits: dict[str, Any] = {}
    if noisy_unknown_records is not None:
        noisy_unk_spks = [r.get("speaker_id") for r in noisy_unknown_records]
        audit_noisy_unk = audit_speaker_disjointness(train_spks, noisy_unk_spks)
        if not audit_noisy_unk.is_valid_audit or not audit_noisy_unk.is_disjoint:
            raise AssertionError(
                f"INVALID OR LEAKED train vs noisy test_unknown audit: {audit_noisy_unk.to_dict()}"
            )
        noisy_audits["train_vs_noisy_test_unknown"] = audit_noisy_unk.to_dict()
    if noisy_known_records is not None:
        noisy_kn_spks = [r.get("speaker_id") for r in noisy_known_records]
        noisy_audits["train_vs_noisy_test_known"] = audit_speaker_disjointness(
            train_spks, noisy_kn_spks
        ).to_dict()

    subsets = build_nested_speaker_stratified_subsets(
        train_records, fractions=(0.10, 0.25, 0.50, 1.00), seed=seed
    )
    subset_stats = {}
    manifests_dir = output_dir / "manifests"
    for frac, recs in subsets.items():
        pct = int(round(frac * 100))
        m_path = manifests_dir / f"kathbath_train_{pct}pct.jsonl"
        write_manifest_jsonl(recs, m_path)
        spks = {str(r.get("speaker_id")) for r in recs}
        subset_stats[f"{pct}%"] = {
            "utterances": len(recs),
            "unique_speakers": len(spks),
            "manifest_path": str(m_path),
        }

    train_texts = [r.get("text", "") for r in train_records]
    lexical_overlap = check_transcript_overlap(train_texts, fleurs_test_texts)

    report = {
        "counts": {
            "train": len(train_records),
            "valid": len(valid_records),
            "test_known": len(test_known_records),
            "test_unknown": len(test_unknown_records),
            "noisy_test_known": len(noisy_known_records) if noisy_known_records is not None else 0,
            "noisy_test_unknown": len(noisy_unknown_records) if noisy_unknown_records is not None else 0,
            "fleurs_test": len(fleurs_test_texts),
        },
        "speaker_audits": {
            "train_vs_test_unknown": audit_train_unknown.to_dict(),
            "valid_vs_test_unknown": audit_valid_unknown.to_dict(),
            "train_vs_test_known": audit_train_known.to_dict(),
            "train_vs_valid": audit_train_valid.to_dict(),
            "valid_vs_test_known": audit_valid_known.to_dict(),
            **noisy_audits,
        },
        "nested_subsets": subset_stats,
        "kathbath_train_vs_fleurs_test_overlap": lexical_overlap.to_dict(),
    }

    report_path = output_dir / "dataset_audit_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Kathbath & FLEURS Tamil splits.")
    parser.add_argument(
        "--clean-tar",
        type=Path,
        required=True,
        help="Path to official IndicSUPERB clean transcripts_n2w.tar",
    )
    parser.add_argument(
        "--noisy-tar",
        type=Path,
        default=None,
        help="Optional path to official IndicSUPERB noisy transcripts_n2w.tar",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audits"),
        help="Directory for manifest JSONLs and audit report",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    splits = parse_indicsuperb_transcripts_tar(args.clean_tar, language="tamil")
    train_recs = splits.get("train", [])
    valid_recs = splits.get("valid", [])
    known_recs = splits.get("test_known", [])
    unknown_recs = splits.get("test_unknown", [])

    noisy_known = None
    noisy_unknown = None
    if args.noisy_tar is not None:
        noisy_splits = parse_indicsuperb_transcripts_tar(args.noisy_tar, language="tamil")
        noisy_known = noisy_splits.get("test_known", [])
        noisy_unknown = noisy_splits.get("test_unknown", [])

    fleurs_ds = load_fleurs_tamil(split="test", streaming=True)
    fleurs_texts = [r["transcription"] for r in fleurs_ds]

    report = audit_from_records(
        train_recs,
        valid_recs,
        known_recs,
        unknown_recs,
        fleurs_texts,
        noisy_known_records=noisy_known,
        noisy_unknown_records=noisy_unknown,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
