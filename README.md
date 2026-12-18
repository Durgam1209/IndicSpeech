# IndicSpeech

Empirical comparative study of **LoRA Parameter-Efficient Fine-Tuning** versus **Full-Model Fine-Tuning** of `openai/whisper-small` for **Tamil (`ta`) Automatic Speech Recognition (ASR)**.

## Project Structure
- `docs/` — Approved Phase 1 research problem, literature review, dataset analysis, experimental design, Kaggle T4 compute budget, and risk analysis.
- `configs/` — Reproducible YAML configs for base Whisper-small, LoRA (`E2`), Full FT (`E3`), and evaluation protocol.
- `src/indicspeech/` — Modular data loading, resampling/preprocessing, deterministic noise injection, speaker/overlap auditing, Tamil Unicode NFC normalization, collator/model factory, and WER/CER/bootstrap metrics.
- `scripts/audit_datasets.py` — Programmatic speaker-disjointness & Kathbath-vs-FLEURS lexical overlap audit script.
- `scripts/run_eval.py` — Unified evaluation CLI (`eval`, `compare` paired bootstrap CI, `gaps` E5/E6 metrics).
- `scripts/run_train.py` — Unified training CLI for LoRA (`E2`, `E4`, `E7`) and Full FT (`E3`) with Kaggle resume & optimizer cleanup.
- `notebooks/kaggle_t4_smoke_test.ipynb` — Minimal Kaggle 1× NVIDIA T4 validation notebook.
- `notebooks/kaggle_phase3_experiments.ipynb` — Staged Phase 3 Kaggle T4 runner (E1 → E7 → E2/E4 → E3 & bootstrap comparison).
- `tests/` — Unit and integration test suite.

## Governance & Logs
- [PROJECT_STATUS.md](PROJECT_STATUS.md) — Current phase, completed artifacts, and active blockers.
- [DECISIONS.md](DECISIONS.md) — Architectural and research decisions made after Phase 1.
- [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) — Verified execution log (only observed results).

## Running Local Tests
```bash
PYTHONPATH=src python -m pytest -v tests
```
