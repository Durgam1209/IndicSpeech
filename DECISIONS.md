# IndicSpeech — Architectural & Research Decisions Log

Phase 1 documents in `docs/` are preserved unmodified. All refinements, verified findings, and Phase 2 engineering decisions are recorded here.

---

## Decision 001 — Preserve Phase 1 Documents Immutably
- **Date:** 2026-12-12
- **Status:** Accepted
- **Rationale:** Preserving `docs/*.md` unmodified prevents silent post-hoc hypothesis shifting and maintains auditability across phases. All subsequent updates are tracked in `DECISIONS.md`, `PROJECT_STATUS.md`, and `EXPERIMENT_LOG.md`.

## Decision 002 — Official Kathbath Evaluation Split Format (`test` vs. `test_unknown`)
- **Date:** 2026-12-12
- **Status:** Verified from raw IndicSUPERB tarball header inspection
- **Finding:** Inspecting the header of `https://objectstore.e2enetworks.net/indic-superb/kathbath/noisy/transcripts_n2w.tar` revealed folder structure `kb_data_noisy_m4a/<lang>/<split>/transcription_n2w.txt` where the splits are named `valid`, `test_known`, and `test` (corresponding to `test_unknown`), with filenames encoding `<utt_id>-<speaker_id>-<m/f>.m4a`.
- **Action:** `scripts/audit_datasets.py` and `src/indicspeech/data/splits.py` explicitly support both `test_unknown` and `test` folder names and parse `<utt_id>-<speaker_id>-<m/f>` directly, enforcing zero speaker intersection between `train` and `test_unknown`.

## Decision 003 — Protect Kaggle `/kaggle/working` via `/tmp` Caching & Streaming
- **Date:** 2026-12-12
- **Status:** Accepted
- **Rationale:** `ai4bharat/Kathbath` (`tamil`) has a `21.41 GB` HF download footprint, exceeding Kaggle's `~19.5 GB` `/kaggle/working` limit.
- **Action:** `load_kathbath_hf()` defaults to `streaming=True`, and `notebooks/kaggle_t4_smoke_test.ipynb` forces `HF_HOME=/tmp/hf_cache` and `HF_DATASETS_CACHE=/tmp/hf_datasets`, streaming `google/fleurs` `ta_in` validation samples for smoke testing.

## Decision 004 — Lossless-Aware Tamil Normalization & Dual Storage
- **Date:** 2026-12-12
- **Status:** Accepted
- **Rationale:** Tamil agglutinative morphology and geminate contrasts (`ப்ப`, `க்க`, `த்த`) make aggressive character collapsing invalid.
- **Action:** `indicspeech.text.tamil_normalizer` performs `NFC` canonicalization, zero-width control character stripping, punctuation-to-space replacement, and whitespace normalization while preserving geminates, vowel lengths, Grantha letters, and spoken forms. `NormalizedTextPair` and `evaluate_predictions()` always retain both raw and normalized strings/metrics.

## Decision 005 — Offline Pure-Python/NumPy Levenshtein & Bootstrap Fallback
- **Date:** 2026-12-12
- **Status:** Accepted
- **Rationale:** Enables deterministic unit testing of WER, CER, and paired bootstrap CIs (`n=1000`) across both lightweight local machines (without `jiwer` installed) and Kaggle GPUs.

## Decision 006 — Phase 2 Final Code Audit Fixes (PEFT `task_type`, Empty-Audit Guard, Canonical Split Names, Kaggle Resume)
- **Date:** 2026-12-12
- **Status:** Accepted & Implemented
- **Findings & Changes:**
  1. **`whisper_factory.py`:** Changed `LoraConfig(..., task_type=TaskType.SEQ_2_SEQ_LM)` to `task_type=None` so PEFT does not inject text-only `input_ids`/`inputs_embeds` kwargs into Whisper's `input_features` forward signature; added `find_latest_checkpoint()` for Kaggle session resume.
  2. **`splits.py` & `loader.py` & `scripts/audit_datasets.py`:** Canonicalized IndicSUPERB `test` folder to `test_unknown`, handled Windows/POSIX path separators, added `--noisy-tar` auditing, and updated `audit_speaker_disjointness()` with `is_valid_audit` so empty or unparsed speaker pools fail loudly rather than silently passing.
  3. **`collator.py` & `metrics.py`:** Added empty-tensor guard before stripping `decoder_start_token_id` and applied Laplace `+1` smoothing to empirical bootstrap $p$-values.
  4. **`notebooks/kaggle_t4_smoke_test.ipynb`:** Replaced destructive `pip install -U` with missing-only dependency installation, dynamic Kaggle repo discovery across `/kaggle/working/*` and `/kaggle/input/*`, explicit `language="tamil", task="transcribe"` in `generate()`, and persistent `/kaggle/working/indicspeech_outputs/smoke_test_report.json` + `checkpoint-1` resume check.

## Decision 007 — Resolve Kaggle Python 3.13 `peft` vs. `torchao==0.10.0` Conflict
- **Date:** 2026-12-18
- **Status:** Accepted & Implemented
- **Finding:** Kaggle's Python 3.13 container pre-installs `torchao==0.10.0` alongside a newer `peft` requiring `torchao>=0.16.0`, causing `ImportError` inside `peft.import_utils.is_torchao_available()`.
- **Action:** Updated Cell 2 of `notebooks/kaggle_t4_smoke_test.ipynb` to probe `import peft` in a clean subprocess and uninstall the unused `torchao` package when that exact conflict occurs, avoiding any risky upgrade of Kaggle's pre-installed CUDA `torch` stack.

## Decision 008 — Phase 2 Validation Gate Passed & Phase 3 Batching Confirmed
- **Date:** 2026-12-18
- **Status:** Verified from Kaggle T4 Execution (`P2-SMOKE-KAGGLE` & `P2-AUDIT-KAGGLE`)
- **Verified Findings:**
  1. Official Kathbath Tamil `test_unknown` (`1,642` clean, `1,377` noisy) and `valid` (`2,770`) have `0` missing speaker IDs and `0` speaker overlap with `test_unknown`, while `valid` shares `20` speakers with `train` and `11` with `test_known`—confirming `valid` must be used solely for seen-speaker checkpoint/hyperparameter selection and `test_unknown` / FLEURS `test` (`0` exact or 5-gram sentence overlap with Kathbath `train`) for generalization evaluation.
  2. Kaggle T4 LoRA smoke test measured `1.8732 GB` peak VRAM at `BS=4` (`15.636 GB` available) and `0.0` reload logit diff, confirming `per_device_train_batch_size=16` (`grad_accum=2`, effective `BS=32`) has ample VRAM headroom for Phase 3 LoRA runs (with steady-state step throughput to be benchmarked in Phase 3 Stage 2).
