"""Speaker-disjoint verification, nested data-efficiency subsets, and lexical overlap audit."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from indicspeech.text.tamil_normalizer import normalize_tamil_text

# IndicSUPERB filename convention: <utt_id>-<speaker_id>-<m/f>.<ext> (supports '-' or '_')
_KATHBATH_FNAME_RE = re.compile(
    r"^(?P<utt>[^-_]+)[-_](?P<spk>\d+)[-_](?P<gender>[mfMF])(?:\.\w+)?$"
)


@dataclass(frozen=True)
class SpeakerAuditReport:
    """Summary of speaker counts and train/eval speaker overlap."""

    train_speakers: int
    eval_speakers: int
    missing_train_speaker_ids: int
    missing_eval_speaker_ids: int
    overlapping_speakers: int
    overlap_ids: list[str]
    is_disjoint: bool
    is_valid_audit: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TranscriptOverlapReport:
    """Summary of exact and 5-gram lexical overlap between two transcript sets."""

    train_unique_sentences: int
    eval_total_sentences: int
    exact_match_count: int
    exact_match_pct: float
    ngram5_high_overlap_count: int
    matched_examples: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_speaker_from_filename(filename: str) -> tuple[str | None, str | None]:
    """Parse (speaker_id, gender) from an IndicSUPERB Kathbath filename.

    Example: '844424931537866-594-f.m4a' -> ('594', 'female').
    """
    stem = Path(filename.replace("\\", "/")).name
    match = _KATHBATH_FNAME_RE.match(stem)
    if not match:
        return None, None
    g_raw = match.group("gender").lower()
    gender = "female" if g_raw == "f" else "male" if g_raw == "m" else "unknown"
    return match.group("spk"), gender


def audit_speaker_disjointness(
    train_speaker_ids: Iterable[str | int | None],
    eval_speaker_ids: Iterable[str | int | None],
) -> SpeakerAuditReport:
    """Verify whether training and evaluation speaker sets are strictly disjoint.

    Refuses to mark empty or unparseable speaker pools as verified disjoint.
    """
    tr_raw = list(train_speaker_ids)
    ev_raw = list(eval_speaker_ids)
    tr_set = {str(s) for s in tr_raw if s is not None and str(s).strip() != ""}
    ev_set = {str(s) for s in ev_raw if s is not None and str(s).strip() != ""}
    missing_tr = sum(1 for s in tr_raw if s is None or str(s).strip() == "")
    missing_ev = sum(1 for s in ev_raw if s is None or str(s).strip() == "")

    overlap = sorted(tr_set & ev_set)
    valid = len(tr_set) > 0 and len(ev_set) > 0 and missing_tr == 0 and missing_ev == 0
    return SpeakerAuditReport(
        train_speakers=len(tr_set),
        eval_speakers=len(ev_set),
        missing_train_speaker_ids=missing_tr,
        missing_eval_speaker_ids=missing_ev,
        overlapping_speakers=len(overlap),
        overlap_ids=overlap,
        is_disjoint=(valid and len(overlap) == 0),
        is_valid_audit=valid,
    )


def build_nested_speaker_stratified_subsets(
    records: Sequence[dict[str, Any]],
    fractions: Sequence[float] = (0.10, 0.25, 0.50, 1.00),
    *,
    speaker_key: str = "speaker_id",
    gender_key: str = "gender",
    seed: int = 42,
) -> dict[float, list[dict[str, Any]]]:
    """Construct nested subsets D_10% <= D_25% <= D_50% <= D_100% stratified by speaker.

    Within each (gender, speaker_id) stratum, utterances are deterministically
    shuffled once using `seed`, and nested prefixes are selected per speaker so
    every speaker remains represented proportionally across data scales.
    """
    sorted_fracs = sorted(fractions)
    if any(f <= 0.0 or f > 1.0 for f in sorted_fracs):
        raise ValueError(f"All fractions must be in (0, 1], got {fractions}")

    rng = np.random.default_rng(seed)
    by_stratum: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        gender = str(rec.get(gender_key, "unknown"))
        spk = str(rec.get(speaker_key, "unknown"))
        by_stratum[(gender, spk)].append(rec)

    shuffled_by_stratum: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for key in sorted(by_stratum.keys()):
        items = list(by_stratum[key])
        perm = rng.permutation(len(items))
        shuffled_by_stratum[key] = [items[i] for i in perm]

    subsets: dict[float, list[dict[str, Any]]] = {}
    for frac in sorted_fracs:
        if frac == 1.0:
            subsets[frac] = [r for key in sorted(shuffled_by_stratum) for r in shuffled_by_stratum[key]]
            continue
        selected: list[dict[str, Any]] = []
        for key in sorted(shuffled_by_stratum):
            items = shuffled_by_stratum[key]
            k = max(1, int(round(len(items) * frac)))
            selected.extend(items[:k])
        subsets[frac] = selected
    return subsets


def _char_ngrams(text: str, n: int = 5) -> set[str]:
    compact = text.replace(" ", "")
    if len(compact) < n:
        return {compact} if compact else set()
    return {compact[i : i + n] for i in range(len(compact) - n + 1)}


def check_transcript_overlap(
    train_texts: Iterable[str],
    eval_texts: Iterable[str],
    *,
    ngram_size: int = 5,
    jaccard_threshold: float = 0.80,
    max_examples: int = 20,
) -> TranscriptOverlapReport:
    """Measure exact and near-duplicate normalized transcript overlap."""
    train_norm = {normalize_tamil_text(t) for t in train_texts if normalize_tamil_text(t)}
    eval_norm_list = [normalize_tamil_text(t) for t in eval_texts if normalize_tamil_text(t)]

    # Build inverted index of 5-grams -> candidate train sentences for fast lookup
    gram_index: dict[str, list[str]] = defaultdict(list)
    train_grams: dict[str, set[str]] = {}
    for s in train_norm:
        grams = _char_ngrams(s, n=ngram_size)
        train_grams[s] = grams
        for g in grams:
            gram_index[g].append(s)

    exact_matches = 0
    near_matches = 0
    matched_examples: list[str] = []

    for ev in eval_norm_list:
        if ev in train_norm:
            exact_matches += 1
            near_matches += 1
            if len(matched_examples) < max_examples:
                matched_examples.append(ev)
            continue

        ev_grams = _char_ngrams(ev, n=ngram_size)
        if not ev_grams:
            continue
        candidates: set[str] = set()
        for g in ev_grams:
            candidates.update(gram_index.get(g, ()))
        best_j = 0.0
        for cand in candidates:
            cg = train_grams[cand]
            union_sz = len(ev_grams | cg)
            if union_sz > 0:
                j = len(ev_grams & cg) / union_sz
                if j > best_j:
                    best_j = j
        if best_j >= jaccard_threshold:
            near_matches += 1
            if len(matched_examples) < max_examples:
                matched_examples.append(ev)

    total_ev = len(eval_norm_list)
    pct = (100.0 * exact_matches / total_ev) if total_ev > 0 else 0.0
    return TranscriptOverlapReport(
        train_unique_sentences=len(train_norm),
        eval_total_sentences=total_ev,
        exact_match_count=exact_matches,
        exact_match_pct=round(pct, 4),
        ngram5_high_overlap_count=near_matches,
        matched_examples=matched_examples,
    )


def write_manifest_jsonl(records: Iterable[dict[str, Any]], path: str | Path) -> int:
    """Write manifest records to a UTF-8 JSONL file, returning row count."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


def load_manifest_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read UTF-8 JSONL manifest records."""
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
