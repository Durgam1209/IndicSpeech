# IndicSpeech — Phase 2 Final Code Audit & Kaggle Readiness Report

**Audit Date:** 2026-12-12  
**Scope:** Full line-by-line review of `src/indicspeech/`, `scripts/audit_datasets.py`, `configs/*.yaml`, `tests/`, and `notebooks/kaggle_t4_smoke_test.ipynb` prior to Kaggle GPU execution.  
**Integrity Notice:** Neither Kaggle T4 GPU execution nor live full-corpus dataset leakage verification has been executed yet; no GPU VRAM numbers or live overlap counts are claimed here.

---

## 1. Module-by-Module Audit (Checklist Items 1–10)

### 1.1 Data Loading & IndicSUPERB Archive Handling (`src/indicspeech/data/loader.py`)
- **Verified:**
  - `load_fleurs_tamil()` loads ungated `google/fleurs` (`ta_in`) and casts `"audio"` to `Audio(sampling_rate=target_sr)` (`16000 Hz`).
  - `load_kathbath_hf()` defaults to `streaming=True` (protecting Kaggle's `/kaggle/working` `19.5 GB` cap from Kathbath's `21.41 GB` download) and raises an actionable `GatedDatasetAuthError` if `HF_TOKEN` or license acceptance is missing.
  - `parse_indicsuperb_transcripts_tar()` reads `transcription_n2w.txt` inside both clean (`kb_data_clean_m4a/...`) and noisy (`kb_data_noisy_m4a/...`) tarballs without downloading multi-gigabyte audio tars.
- **Audit Fixes Applied:**
  - Normalized Windows/POSIX tar member paths (`.replace("\\", "/")`) so archive parsing behaves identically on Windows and Kaggle Linux.
  - Canonicalized IndicSUPERB's `test` folder name (verified directly in the first `425,390` bytes of `noisy/transcripts_n2w.tar`) to `"test_unknown"` so both clean and noisy `test_known` / `test_unknown` splits map consistently.

### 1.2 Preprocessing & Deterministic Noise (`preprocessing.py`, `noise.py`)
- **Verified:**
  - `resample_to_mono_16k()` handles both `(channels, samples)` and `(samples, channels)` multi-channel layouts and resamples via `librosa.resample` to `16000 Hz` `float32`.
  - `prepare_whisper_sample()` produces `(80, 3000)` `input_features`, computes `duration_sec`, preserves both `raw_text` and `norm_text`, and tracks `exceeded_max_tokens` against `max_label_tokens=448`.
  - `add_deterministic_noise()` generates seeded `white` or `1/f` `pink` noise scaled to exact target SNR in dB, returning a clipped `float32` copy.

### 1.3 Speaker Splits & Lexical Overlap Audit (`splits.py`, `scripts/audit_datasets.py`)
- **Verified:**
  - `extract_speaker_from_filename()` parses `<utt_id>-<speaker_id>-<m/f>.<ext>` using POSIX-normalized paths (`\\` → `/`) and supports both `-` and `_` delimiters.
  - `build_nested_speaker_stratified_subsets()` builds strictly nested subsets ($D_{10\%} \subset D_{25\%} \subset D_{50\%} \subset D_{100\%}$) stratified by `(gender, speaker_id)` deterministically (`seed=42`).
  - `check_transcript_overlap()` computes normalized exact match and 5-gram character Jaccard overlap between Kathbath `train` and FLEURS `ta_in` `test`.
- **Audit Fixes Applied:**
  - **Closed silent-pass bug:** `audit_speaker_disjointness()` now computes `missing_train_speaker_ids`, `missing_eval_speaker_ids`, and `is_valid_audit`. Empty or unparseable speaker pools can no longer falsely report `is_disjoint=True`.
  - Removed the unverified `--use-hf-streaming` fallback from `scripts/audit_datasets.py` (since HF Kathbath lacks `test_unknown`, running without `--clean-tar` cannot certify `train` vs. `test_unknown` disjointness) and added `--noisy-tar` support so both clean and noisy `test_known`/`test_unknown` splits are audited against official metadata.
  - Verified that FLEURS `ta_in` (`test`, 591 rows) is completely independent in collection provenance (Google FLoRes-101 translated Wikipedia vs. AI4Bharat Karya Indian-context sentences), with live transcript overlap checking wired into `audit_datasets.py`.

### 1.4 Tamil Normalization (`src/indicspeech/text/tamil_normalizer.py`)
- **Verified:**
  - Uses `unicodedata.normalize("NFC", text)` (not `NFKC`), preserving all Tamil vowels, consonants, *pulli* (`்`), *aytham* (`ஃ`), geminates (`ப்ப`, `க்க`, `த்த`), and Grantha letters (`ஜ, ஷ, ஸ, ஹ`).
  - Strips only zero-width control chars (`\u200b`, `\u200c`, `\u200d`, `\ufeff`, `\u00ad`) and ASCII/Unicode punctuation (replaced with spaces so adjacent words never merge).
  - `NormalizedTextPair` stores `raw_reference`, `raw_prediction`, `norm_reference`, and `norm_prediction` separately.

### 1.5 Model Factory & Collator (`whisper_factory.py`, `collator.py`)
- **Verified & Fixed:**
  - **Critical PEFT fix:** Replaced `LoraConfig(..., task_type=TaskType.SEQ_2_SEQ_LM)` with `task_type=None` in `whisper_factory.py`, preventing PEFT's `PeftModelForSeq2SeqLM` wrapper from injecting text-only `input_ids`/`inputs_embeds` kwargs into Whisper's `input_features` forward pass.
  - Confirmed `model.enable_input_require_grads()` is set whenever `use_lora=True` and `gradient_checkpointing=True`.
  - Added empty-tensor guard (`labels.numel() > 0 and labels.shape[1] > 0`) in `DataCollatorSpeechSeq2SeqWithPadding` before stripping `decoder_start_token_id`.
  - Added `find_latest_checkpoint(output_dir)` to locate the highest-step `checkpoint-<step>` directory for Kaggle session resume.

### 1.6 WER/CER & Bootstrap Confidence Intervals (`evaluation/metrics.py`)
- **Verified & Fixed:**
  - `compute_wer_cer_counts()` and `compute_wer_and_cer()` aggregate total edit distances and total reference words/characters across the corpus (`100 * sum(edits) / sum(ref_tokens)`), rather than averaging per-utterance ratios.
  - `paired_bootstrap_ci()` resamples per-utterance `(edit, total)` pairs (`n_resamples=1000`, `seed=42`) to form exact corpus-level bootstrap CIs and paired differences (`A - B`), updated with Laplace `+1` smoothing for the empirical two-sided $p$-value (`2 * (min_tail + 1) / (n_resamples + 1)`).

### 1.7 Kaggle Notebook Portability, Secrets & Resume (`notebooks/kaggle_t4_smoke_test.ipynb`)
- **Verified & Fixed:**
  - **Dependency safety:** Replaced `pip install -U ...` with import checking that installs only missing packages (`transformers`, `peft`, `datasets`, `accelerate`, `evaluate`, `jiwer`, `librosa`, `soundfile`) without breaking Kaggle's pre-installed CUDA PyTorch/NumPy ABI.
  - **Credential safety:** Pulls `HF_TOKEN` via `kaggle_secrets.UserSecretsClient().get_secret("HF_TOKEN")`, immediately deletes the temporary variable, and never logs or prints token contents.
  - **Path portability:** Dynamically discovers `src/indicspeech/__init__.py` across `Path.cwd()`, `/kaggle/working/*`, and `/kaggle/input/*` (Linux POSIX paths); caches HF downloads to `/tmp/hf_cache` and `/tmp/hf_datasets`; persists outputs to `/kaggle/working/indicspeech_outputs`.
  - **Resume safety:** Saves adapter under `/kaggle/working/indicspeech_outputs/smoke_lora_runs/checkpoint-1`, verifies `find_latest_checkpoint()` discovers it, reloads weights, runs `generate(..., language="tamil", task="transcribe")`, and writes persistent `smoke_test_report.json`.

---

## 2. Remaining Code Defects & Open Limitations Inventory

| ID | Category | Description | Impact / Phase 3 Action |
|---|---|---|---|
| **D1** | Local Environment Gap | `transformers`, `peft`, `accelerate`, `evaluate`, and `jiwer` are not installed on the local Windows CPU environment (`torch 2.14.0+cpu`). Therefore, `whisper_factory.py` (`load_whisper_model`, `get_peft_model`) has **not** been executed locally yet—only its static structure and `find_latest_checkpoint()` were tested locally. | Verified first on Kaggle in `kaggle_t4_smoke_test.ipynb` Cells 4–7. |
| **D2** | Unexecuted Live Audit | Because of local network timeouts (`objectstore.e2enetworks.net` stalled at `425 KB / 14.92 MB`) and missing local `HF_TOKEN`, `scripts/audit_datasets.py` has been verified on a synthetic IndicSUPERB tar integration test, **not** yet on the full `199.32 MB` Tamil tarball + `google/fleurs` `test`. | Run Cell 8 of `kaggle_t4_smoke_test.ipynb` (or `audit_datasets.py` on Kaggle) before any training. |
| **D3** | Deferred Phase 3 Training CLI | `scripts/run_train.py`, `scripts/run_eval.py`, and `src/indicspeech/training/trainer.py` are **intentionally not created yet** per Phase 2 boundaries ("Do not begin Phase 3 training yet"). | Implement in Phase 3 immediately after smoke-test VRAM/throughput metrics and live speaker audit succeed. |
| **D4** | Low-Resource Rounding in Subsets | In `build_nested_speaker_stratified_subsets()`, `k = max(1, int(round(len(items) * frac)))` guarantees every speaker stays in the `10%` slice, which slightly over-represents speakers with `< 5` utterances. | Acceptable for Kathbath (~694 avg utts/speaker), and exact counts/hours are logged in `dataset_audit_report.json`. |

---

## 3. Work Status Separation

| Status | Verified Items |
|---|---|
| **Completed** | Repo structure (`src/`, `configs/`, `scripts/`, `tests/`, `notebooks/`, `docs/`); Tamil normalizer; FLEURS/Kathbath/IndicSUPERB loaders; speaker-disjointness & 5-gram overlap auditor; nested subset builder; deterministic SNR noise mixer; `DataCollatorSpeechSeq2SeqWithPadding`; `whisper_factory.py` with `task_type=None` & `find_latest_checkpoint()`; corpus WER/CER + paired bootstrap CIs; validated 9-cell (1 markdown + 8 code) Kaggle T4 smoke-test notebook. |
| **Locally Tested (`pytest`)** | **`17 passed in 31.78s`** (`python -m pytest -v c:\projects\IndicSpeech\tests` after final audit edits): covers Tamil NFC & geminate preservation (5 tests), speaker filename parsing & leakage/missing-ID guards & nested subsets & 5-gram overlap (4 tests), 48→16 kHz resampling & deterministic 10 dB SNR noise (2 tests), corpus WER/CER & raw/norm separation & bootstrap CIs (3 tests), collator shape/`-100` masking (mocked processor) + tar-to-manifest integration + `find_latest_checkpoint()` (3 tests). Notebook validated via `nbformat.validate()`. |
| **Externally Pending (Kaggle / User)** | 1) Accept `ai4bharat/Kathbath` gated license on Hugging Face and add `HF_TOKEN` to Kaggle Secrets.<br>2) Run `notebooks/kaggle_t4_smoke_test.ipynb` on Kaggle **GPU T4 x1** to observe real VRAM, ms/step, `PeftModel` forward/backward/generate behavior, and `smoke_test_report.json`.<br>3) Run `scripts/audit_datasets.py` on Kaggle against official `clean/transcripts_n2w.tar`, `noisy/transcripts_n2w.tar`, and `google/fleurs` `ta_in` `test` to obtain real speaker counts and overlap metrics. |

---

## 4. Exact Kaggle Execution Checklist

1. **Kaggle Account & Repo Setup:**
   - Accept terms at `https://huggingface.co/datasets/ai4bharat/Kathbath`.
   - Upload `IndicSpeech` to a Kaggle Dataset (or `git clone` into `/kaggle/working/IndicSpeech` with Internet ON).
2. **Notebook Settings (Kaggle UI):**
   - Open `notebooks/kaggle_t4_smoke_test.ipynb`.
   - Set **Accelerator = `GPU T4 x1`**.
   - Set **Internet = `On`**.
   - In **Add-ons → Secrets**, attach `HF_TOKEN` (optional for Cells 1–7, required if streaming HF Kathbath later).
3. **Run Smoke Test (Cells 1–7):**
   - Execute Cells 1–7 sequentially. Confirm:
     - Cell 1 prints `Persistent output dir: /kaggle/working/indicspeech_outputs`.
     - Cell 3 prints `Tesla T4` (~15–16 GB VRAM).
     - Cell 4 prints `1,769,472` trainable params (`~0.732%`).
     - Cell 6 succeeds with non-zero LoRA gradients, `0` frozen gradients, and prints actual `Peak GPU VRAM` and `Step time`.
     - Cell 7 prints `Reload logit max abs diff < 1e-3`, `sample_eval`, and writes `/kaggle/working/indicspeech_outputs/smoke_test_report.json`.
4. **Run Live Official Dataset & Leakage Audit (Cell 8):**
   - Uncomment and run Cell 8 to download `clean/transcripts_n2w.tar` (`199.32 MB`) and `noisy/transcripts_n2w.tar` (`14.92 MB`) into `/tmp`, and execute `scripts/audit_datasets.py`.
   - Inspect `/kaggle/working/indicspeech_outputs/audits/dataset_audit_report.json`: confirm `train_vs_test_unknown.is_disjoint == true`, `train_vs_noisy_test_unknown.is_disjoint == true`, and check `kathbath_train_vs_fleurs_test_overlap`.
5. **Report Back Before Phase 3:**
   - Save/download `smoke_test_report.json` and `dataset_audit_report.json` and log observed numbers into `EXPERIMENT_LOG.md` before beginning Phase 3 training scripts.
