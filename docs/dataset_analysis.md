# IndicSpeech — Dataset Inspection, Feasibility & Selection

All metadata below was verified directly from the Hugging Face Datasets API, `datasets-server.huggingface.co`, and primary dataset papers/repositories (`AI4Bharat/IndicSUPERB`, `AI4Bharat/IndicVoices`, `AI4Bharat/Vistaar`, and `google/fleurs`) without downloading the full audio corpora.

---

## 1. Detailed Dataset Inspections (Tamil Availability)

### 1.1 Primary Candidate: `ai4bharat/Kathbath`
- **Repository:** https://huggingface.co/datasets/ai4bharat/Kathbath (Paper: Javed et al., 2022, *IndicSUPERB*, https://arxiv.org/abs/2208.11761; GitHub: https://github.com/AI4Bharat/IndicSUPERB)
- **Tamil Availability:** Yes (`config_name: "tamil"`).
- **Sample Count & Hours (Verified):**
  - **Hugging Face Parquet (`ai4bharat/Kathbath`, `tamil`):**
    - `train`: **95,762 examples** (`19.70 GB` unpacked / `~172 hours` per IndicSUPERB Table 3: 80h male + 92h female).
    - `valid`: **2,770 examples** (`600 MB` / `~5 hours`: 2.5h male + 2.5h female).
    - Total HF download size for `tamil`: **21.41 GB** (`21,412,884,391` bytes).
  - **IndicSUPERB / Vistaar Official Benchmark Splits (Tamil Total):**
    - **185.1 hours clean** (`train` ~172h, `valid` 5h, `test_known` 5h, `test_unknown` 3h) + **95.8 hours noisy** (with `test_known_noisy` and `test_unknown_noisy` test splits).
    - **158 total speakers** (116 male, 42 female) and **171k unique words**.
- **Train / Validation / Test Splits:**
  - *Critical Inspection Finding:* The Hugging Face repo `ai4bharat/Kathbath` exposes **only `train` and `valid`** in its `tamil` Parquet config! The held-out evaluation splits (`test_known` clean/noisy and `test_unknown` clean/noisy) are distributed separately through the **AI4Bharat IndicSUPERB** (`indic-superb/kathbath/...`) and **Vistaar** (`vistaar_benchmarks/kathbath.zip`, `kathbath_noisy.zip`) releases.
- **Audio Sampling Rate & Format:**
  - HF Parquet: `Audio` feature (standardized **16 kHz** WAV/audio arrays).
  - Raw IndicSUPERB archive: `.m4a` files (requiring decoding/resampling to **16,000 Hz mono WAV** via `ffmpeg` / `torchaudio` / `datasets.Audio(sampling_rate=16000)`).
- **Transcript Format:**
  - Single `text` (`string`) column in Tamil Unicode script. Per IndicSUPERB (`transcripts_n2w.tar`), transcripts use **number-to-word (`n2w`) normalized text** without rich punctuation.
- **Speaker Metadata Availability:**
  - **Yes — explicit `speaker_id` (`int64`) and `gender` (`string`) columns** in HF schema (`fname`, `text`, `audio_filepath`, `lang`, `duration`, `gender`, `speaker_id`). In raw IndicSUPERB archives, speaker ID and gender are encoded in filenames (e.g., `<utt_id>-<speaker_id>-<m/f>.m4a`).
  - **Speaker-Disjoint Split Feasibility:** **High.** With `speaker_id` present, we can strictly enforce speaker-disjoint splits—and **must** audit `valid` vs. `train` because IndicSUPERB explicitly notes that some speakers in `test_known` also appear in `valid`.
- **Recording Conditions:**
  - Crowdsourced read speech collected on mobile devices across India using Microsoft's **Karya** Android app.
  - Clean splits passed human verification; **noisy splits (`95.8h` Tamil)** consist of clips rejected during verification due to background noise and recording artifacts.
- **License & Access Restrictions:**
  - License: **`cc-by-4.0`** on HF (`CC0` packaging on IndicSUPERB GitHub).
  - Access: **Gated (`gated: auto`)** on Hugging Face — requires an HF account, accepting terms on the dataset card, and passing `HF_TOKEN`. IndicSUPERB/Vistaar objectstore archives are publicly downloadable via URL.
- **Download Requirements:**
  - `21.41 GB` for HF `tamil` config alone. On Kaggle (where `/kaggle/working` is capped at ~19.5 GB), downloading the full HF cache into `/kaggle/working` will fail; we must use `/tmp` / `/kaggle/temp` or streaming/sharded preparation.
- **Suitability for LoRA & Full Fine-Tuning:**
  - **Excellent.** 172h train provides ample scale for 10% (~17h), 25% (~43h), 50% (~86h), and 100% (~172h) data-efficiency curves (**E4**), while `speaker_id` enables clean speaker-disjoint evaluation (**E6**) and `Kathbath-Hard` enables natural noise testing (**E5**).

---

### 1.2 Alternative Candidate: `google/fleurs`
- **Repository:** https://huggingface.co/datasets/google/fleurs (Paper: Conneau et al., 2022, *FLEURS*, https://arxiv.org/abs/2205.12446)
- **Tamil Availability:** Yes (`config_name: "ta_in"`).
- **Sample Count & Hours (Verified via `datasets-server`):**
  - `train`: **2,367 rows** (`1.99 GB` parquet; ~6 hours)
  - `validation`: **377 rows** (`288 MB` parquet; ~1.25 hours)
  - `test`: **591 rows** (`489 MB` parquet; ~2.1 hours)
  - Total `ta_in`: **3,335 rows**, **2.76 GB** (`2,764,762,962` bytes).
- **Train / Validation / Test Splits:** All three (`train`, `validation`, `test`) are publicly hosted on Hugging Face.
- **Audio Sampling Rate & Format:** **`16,000 Hz`** (`Audio(sampling_rate=16000)`), stored cleanly in Parquet.
- **Transcript Format:**
  - Provides **two** transcript columns: `transcription` (normalized text) and `raw_transcription` (unnormalized/punctuated text), enabling exact ablation of normalization impact.
- **Speaker Metadata Availability:**
  - **No `speaker_id` column.** Exact HF schema features: `id`, `num_samples`, `path`, `audio`, `transcription`, `raw_transcription`, `gender` (`male`/`female`/`other`), `lang_id`, `language`, `lang_group_id`.
  - **Speaker-Disjoint Split Feasibility:** The FLEURS paper states that `train`/`validation` and `test` were partitioned with **disjoint speakers** (target 7:1:2 ratio, 3 recordings per FLoRes sentence by different native speakers). However, without a `speaker_id` column in the HF dataset, users **cannot** independently subdivide `train` or `validation` into custom speaker-disjoint splits.
- **Recording Conditions:**
  - Crowdsourced read speech of translated Wikipedia sentences (FLoRes-101) recorded largely in quiet/home settings with human validation.
- **License & Access Restrictions:**
  - License: **`cc-by-4.0`**.
  - Access: **Ungated (`gated: False`)** — immediately accessible with zero authentication.
- **Download Requirements:**
  - Very lightweight: **2.76 GB** total, or **489 MB** for `test` alone. Easily fits in both local and Kaggle environments.
- **Suitability for LoRA & Full Fine-Tuning:**
  - **Poor as a primary training set** (~6 hours train is too small for 10%–100% scaling curves and lacks `speaker_id` metadata).
  - **Ideal as an independent out-of-domain evaluation benchmark** (`ta_in` `test`, 591 utterances) and for quick smoke-testing.

---

### 1.3 Additional Candidate: `ai4bharat/IndicVoices`
- **Repository:** https://huggingface.co/datasets/ai4bharat/IndicVoices (Paper: Javed et al., 2024, https://arxiv.org/abs/2403.01926)
- **Tamil Availability:** Yes (`config_name: "tamil"`).
- **Sample Count & Hours (Verified):**
  - **Hugging Face Parquet (`ai4bharat/IndicVoices`, `tamil`):**
    - `train`: **422,963 examples** (`58.61 GB` unpacked)
    - `valid`: **5,276 examples** (`553 MB` unpacked)
    - Total HF download size for `tamil`: **85.19 GB** (`85,187,207,346` bytes).
  - *(Note: The original March 2024 arXiv v1 paper Table 6 reported 863 train speakers / 100h, 195 test speakers / 5h, and 1h valid; the current Hugging Face repository reflects a substantially larger expanded corpus release.)*
- **Train / Validation / Test Splits:**
  - HF exposes **only `train` and `valid`** (`test` is withheld on HF).
- **Audio Sampling Rate & Format:**
  - HF `Audio` feature (`samples` count provided; standard 16 kHz in HF ASR packaging, downsampled from field recordings per IndicVoices pipeline).
- **Transcript Format:**
  - Rich multi-tier transcripts: `text`, `verbatim`, `normalized`, `unsanitized_verbatim`, `unsanitized_normalized`.
- **Speaker Metadata Availability:**
  - **Very rich (`speaker_id: string`):** includes `speaker_id`, `gender`, `age_group`, `job_type`, `qualification`, `area`, `district`, `state`, `occupation`, `scenario`, `task_name`, `verification_report`.
  - **Speaker-Disjoint Split Feasibility:** High (explicit `speaker_id` + district metadata).
- **Recording Conditions:**
  - Field-collected natural and spontaneous speech across Tamil Nadu districts: predominantly **extempore (~74–76%)** and **conversational (~15–17%)**, with ~8–9% read speech; realistic ambient backgrounds and regional dialects.
- **License & Access Restrictions:**
  - License: **`cc-by-4.0`**.
  - Access: **Gated (`gated: auto`)** on Hugging Face.
- **Download Requirements:**
  - **85.19 GB** download for Tamil alone—**infeasible** to download/cache cleanly inside a standard Kaggle T4 session (`19.5 GB` `/kaggle/working`, limited scratch disk and session timeout).
- **Suitability for LoRA & Full Fine-Tuning:**
  - Unsuitable as our Phase 2–3 primary training set due to the **85.2 GB** storage bottleneck on Kaggle and missing public `test` split on HF.
  - Valuable future extension (via `streaming=True` on `valid` `5,276` clips / `553 MB`) for evaluating how read-trained models perform on **spontaneous/colloquial Tamil**.

---

## 2. Dataset Comparison Table

| Criterion | `ai4bharat/Kathbath` (Tamil) | `google/fleurs` (`ta_in`) | `ai4bharat/IndicVoices` (Tamil) |
|---|---|---|---|
| **Tamil Available?** | Yes (`tamil`) | Yes (`ta_in`) | Yes (`tamil`) |
| **HF Sample Count** | `train`: 95,762<br>`valid`: 2,770 | `train`: 2,367<br>`val`: 377<br>`test`: 591 | `train`: 422,963<br>`valid`: 5,276 |
| **Approx. Tamil Hours** | **185.1h clean + 95.8h noisy** (IndicSUPERB); ~172h train | **~9.3–12h total** (~6h train, ~1.25h val, ~2.1h test) | **100h train / 5h test / 1h val** (v1 paper); expanded on HF |
| **Public Splits on HF** | `train`, `valid` (`test_known`/`test_unknown` clean & noisy via IndicSUPERB/Vistaar) | `train`, `validation`, `test` | `train`, `valid` (no `test` on HF) |
| **Sampling Rate** | 16 kHz (HF); `.m4a` resampled to 16 kHz (raw) | 16 kHz | 16 kHz (HF ASR packaging) |
| **Transcript Format** | `text` (normalized `n2w`, no punctuation) | `transcription` (norm) & `raw_transcription` (punctuated) | `text`, `verbatim`, `normalized`, `unsanitized_*` |
| **Speaker ID Column?** | **Yes** (`speaker_id: int64`, `gender`) | **No** (`gender` only; paper guarantees train/test speaker disjointness) | **Yes** (`speaker_id: string`, `gender`, `age`, `district`) |
| **Recording Style** | Crowdsourced read speech (Karya mobile app; clean + rejected noisy) | Crowdsourced read Wikipedia (FLoRes-101, quiet/home) | Field-collected spontaneous, extempore, conversational & read |
| **License & Access** | `cc-by-4.0`, **Gated (`auto`)** on HF (IndicSUPERB/Vistaar open URLs) | `cc-by-4.0`, **Ungated / Open** | `cc-by-4.0`, **Gated (`auto`)** on HF |
| **HF Download Size** | **21.41 GB** | **2.76 GB** (`test` = **489 MB**) | **85.19 GB** |
| **Kaggle T4 Feasibility** | **Feasible** (cache in `/tmp` or stream/shard subsets) | **Trivial** | **Infeasible** for full download on Kaggle |
| **Recommended Role** | **Primary Training + In-Domain / Speaker / Noise Eval** | **Independent Cross-Domain Eval (`test`) + Smoke Test** | **Out-of-scope for Phase 2–3 training; optional streaming spontaneous eval** |

---

## 3. Dataset Selection, Overlap, and Leakage Analysis

### Recommended Split Strategy
1. **Primary Training & In-Domain Evaluation Dataset:** `ai4bharat/Kathbath` (`tamil`) paired with the official IndicSUPERB/Vistaar Kathbath evaluation splits (`test_known` clean, `test_unknown` clean, `test_known` noisy, `test_unknown` noisy).
   - *Fallback/Verification Rule:* Because HF `ai4bharat/Kathbath` only exposes `train` and `valid`, and IndicSUPERB notes that `valid` shares speakers with `test_known`, Phase 2 will:
     1. Obtain the official `test_known` and `test_unknown` (clean & noisy) sets from `AI4Bharat/IndicSUPERB` / `Vistaar` **OR** (if using HF Parquet exclusively) construct an explicit **internal speaker-disjoint dev/test split** by holding out `speaker_id`s from `train` via `GroupShuffleSplit` (`0%` speaker overlap verified programmatically).
     2. Run a mandatory **speaker-ID intersection check** (`set(train_speakers) & set(eval_speakers)`) before any training or evaluation run.
2. **Independent Out-of-Domain Evaluation Dataset:** `google/fleurs` (`ta_in`, `test` split: **591 utterances**, **489 MB**).

### Overlap & Data Leakage Audit (Required Evidence)
We do **not** claim two datasets are independent without checking both provenance and potential overlap:

1. **Kathbath Train vs. FLEURS `ta_in` Test (Cross-Dataset Independence):**
   - *Collection & Speaker Independence:* Kathbath was collected via AI4Bharat's Karya mobile platform across Indian speakers reading Indian-domain sentences (IndicSUPERB, 2022), whereas FLEURS was collected independently by Google using FLoRes-101 translated English Wikipedia sentences (Conneau et al., 2022). Speaker pools and acoustic environments are distinct.
   - *Residual Lexical Risk:* Because FLoRes-101 derives from Wikipedia and Indian ASR corpora sometimes sample Wikipedia text, Phase 2 must run an **automated normalized transcript overlap check** (exact string + 5-gram Jaccard similarity between Kathbath `train` and FLEURS `test`) and filter/report any incidental sentence overlap.
2. **Pretrained `openai/whisper-small` vs. Evaluation Sets (Pretraining Contamination):**
   - `openai/whisper-small` was trained prior to September 2022 on 680k hours of weakly supervised internet audio (Radford et al., 2022).
   - **FLEURS (`ta_in`):** Released in May 2022 specifically as a benchmark; OpenAI explicitly used FLEURS as a **zero-shot evaluation benchmark** (reporting 35.2% WER for `whisper-small` Tamil), though web-scraped Wikipedia audio cannot be mathematically proven 100% disjoint from public Wikipedia sentences.
   - **Kathbath:** Released in August 2022 via Karya/IndicSUPERB and gated on Hugging Face; its crowdsourced mobile recordings were not part of Whisper's web-scraped pretraining corpus.
3. **Why Not Common Voice Tamil (`cv`) as Primary Evaluation?**
   - Whisper Table 11 explicitly evaluated Common Voice 9 Tamil (`28.7%` WER), and Mozilla Common Voice audio has long been publicly mirrored on the web—carrying higher risk of pretraining web-crawl overlap than Kathbath and FLEURS `test`. (Common Voice remains useful only as a secondary reference if desired.)
