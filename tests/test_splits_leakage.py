"""Unit tests for speaker-disjoint split verification, subsets, and lexical overlap."""

import pytest

from indicspeech.data.splits import (
    audit_speaker_disjointness,
    build_nested_speaker_stratified_subsets,
    check_transcript_overlap,
    extract_speaker_from_filename,
)


def test_extract_speaker_from_indicsuperb_filename():
    spk, gender = extract_speaker_from_filename("844424931537866-594-f.m4a")
    assert spk == "594"
    assert gender == "female"

    spk2, gender2 = extract_speaker_from_filename("844424931029859-102-m.wav")
    assert spk2 == "102"
    assert gender2 == "male"


def test_speaker_disjointness_audit_detects_leakage_and_missing():
    clean = audit_speaker_disjointness(["1", "2", "3"], ["4", "5"])
    assert clean.is_valid_audit is True
    assert clean.is_disjoint is True
    assert clean.overlapping_speakers == 0

    leaked = audit_speaker_disjointness(["1", "2", "3"], ["3", "4"])
    assert leaked.is_valid_audit is True
    assert leaked.is_disjoint is False
    assert leaked.overlapping_speakers == 1
    assert leaked.overlap_ids == ["3"]

    empty_eval = audit_speaker_disjointness(["1", "2"], [])
    assert empty_eval.is_valid_audit is False
    assert empty_eval.is_disjoint is False

    unparsed = audit_speaker_disjointness(["1", "2"], [None])
    assert unparsed.is_valid_audit is False
    assert unparsed.is_disjoint is False
    assert unparsed.missing_eval_speaker_ids == 1


def test_nested_speaker_stratified_subsets_are_strictly_nested():
    records = []
    for spk in range(1, 5):
        gender = "male" if spk <= 2 else "female"
        for i in range(20):
            records.append({"fname": f"u{spk}_{i}", "speaker_id": str(spk), "gender": gender})

    subsets = build_nested_speaker_stratified_subsets(
        records, fractions=(0.10, 0.25, 0.50, 1.00), seed=42
    )
    fnames_10 = {r["fname"] for r in subsets[0.10]}
    fnames_25 = {r["fname"] for r in subsets[0.25]}
    fnames_50 = {r["fname"] for r in subsets[0.50]}
    fnames_100 = {r["fname"] for r in subsets[1.00]}

    assert fnames_10 < fnames_25 < fnames_50 < fnames_100
    assert len(fnames_100) == 80
    # Every speaker remains represented even at 10%
    assert {r["speaker_id"] for r in subsets[0.10]} == {"1", "2", "3", "4"}


def test_transcript_overlap_detects_exact_and_near_duplicates():
    train = [
        "சென்னை தமிழ்நாட்டின் தலைநகரம் ஆகும்",
        "இன்று வானிலை மிகவும் நன்றாக உள்ளது",
    ]
    eval_texts = [
        "சென்னை, தமிழ்நாட்டின் தலைநகரம் ஆகும்.",  # exact after normalization
        "இன்று வானிலை மிகவும் நன்றாக உள்ளது என்று கூறினார்",  # 5-gram overlap check
        "புதிய அறிவியல் கண்டுபிடிப்பு வெளியானது",  # disjoint
    ]
    report = check_transcript_overlap(train, eval_texts, jaccard_threshold=0.55)
    assert report.exact_match_count == 1
    assert report.ngram5_high_overlap_count >= 2
