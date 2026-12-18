# IndicSpeech — Experimental Design, Evaluation Methodology & Repository Architecture

---

## 1. Base Model Architecture & LoRA Parameterization (`openai/whisper-small`)

From `openai/whisper-small/config.json`, the exact model specification is:
- **Architecture:** Encoder-Decoder Transformer (`WhisperForConditionalGeneration`)
- **Hidden dimension ($d_{\text{model}}$):** `768`
- **Encoder:** 2 Conv1D front-end layers (`80 -> 768`, kernel=3, stride 1 then stride 2) + fixed sinusoidal positional embeddings (`1500 × 768`) + `12` Transformer layers (`12` attention heads, $d_{\text{head}}=64$, `encoder_ffn_dim = 3072`).
- **Decoder:** `12` Transformer layers (causal self-attention + cross-attention + FFN `3072`, `12` heads) + learned positional embeddings (`448 × 768`) + tied token embedding / LM head (`51,865 × 768`).
- **Total parameters:** **`241,734,912`** (~241.73M); **`240,582,912`** (~240.58M) trainable in full fine-tuning (excluding fixed encoder sinusoidal positional embeddings `1,152,000`).

### Tensor-Shape Walkthrough (Implementation Grounding)
1. **Audio Input:** Raw 16 kHz mono waveform of length $T \le 480{,}000$ samples (30s) $\rightarrow$ `WhisperFeatureExtractor` computes 80-bin log-Mel spectrogram:
   $$\mathbf{X}_{\text{mel}} \in \mathbb{R}^{B \times 80 \times 3000}$$
2. **Encoder Front-End:** `conv1` (stride 1) + `conv2` (stride 2) halves the time dimension (`3000 -> 1500`) and projects to $d_{\text{model}}$:
   $$\mathbf{H}_0 \in \mathbb{R}^{B \times 1500 \times 768} \xrightarrow{12 \text{ Enc Layers}} \mathbf{H}_{\text{enc}} \in \mathbb{R}^{B \times 1500 \times 768}$$
3. **Decoder & Loss:** Teacher-forced Tamil token IDs $\mathbf{Y} \in \mathbb{Z}^{B \times L_{\text{tgt}}}$ ($L_{\text{tgt}} \le 448$, prompt prefix `<|startoftranscript|><|ta|><|transcribe|><|notimestamps|>`), padded label positions masked to `-100`:
   $$\mathbf{Z} \in \mathbb{R}^{B \times L_{\text{tgt}} \times 51865}$$
   *Watchout:* Tamil UTF-8 characters can split into multiple Whisper BPE tokens; Phase 2 data inspection must log `max(L_tgt)` across Kathbath/FLEURS to verify truncation at `448` does not occur.

### LoRA Injection & Exact Parameter Count
For any adapted linear weight $W_0 \in \mathbb{R}^{768 \times 768}$, LoRA learns $A \in \mathbb{R}^{r \times 768}$ and $B \in \mathbb{R}^{768 \times r}$:
$$h = W_0 x + \frac{\alpha}{r} B A x, \quad \Delta\text{params per layer} = 2 \cdot r \cdot 768$$
Across Whisper-small's **36 attention blocks** (12 encoder self-attn + 12 decoder self-attn + 12 decoder cross-attn):

| LoRA Target Modules | Adapted Matrices | Rank $r=4$ | Rank $r=8$ | Rank $r=16$ | Rank $r=32$ |
|---|---|---|---|---|---|
| `["q_proj", "v_proj"]` | 72 | 442,368 (0.183%) | 884,736 (0.366%) | 1,769,472 (0.732%) | 3,538,944 (1.464%) |
| `["q_proj", "k_proj", "v_proj", "out_proj"]` | 144 | 884,736 (0.366%) | 1,769,472 (0.732%) | 3,538,944 (1.464%) | 7,077,888 (2.928%) |

---

## 2. Detailed Experiment Specifications (E1–E7)

All experiments enforce: fixed random seed (`42`), `language="ta"`, `task="transcribe"`, `forced_decoder_ids=None`, deterministic greedy decoding (`num_beams=1`) as primary reported decoding (with optional beam=4 ablation logged separately), and unified evaluation scripts storing both raw and normalized predictions.

### E1: Zero-Shot `openai/whisper-small` Baseline (Tests RQ1, RQ2)
- **Objective:** Establish the unadapted zero-shot Tamil ASR baseline across all evaluation sets.
- **Datasets:** Kathbath `valid`, Kathbath `test_known` (clean), Kathbath `test_unknown` (clean & noisy), FLEURS `ta_in` `test` (591 clips).
- **Configuration:** Pretrained `openai/whisper-small` in FP16 inference mode; prompt `<|ta|><|transcribe|><|notimestamps|>`, `max_new_tokens=225`.
- **Variables:** IV = Evaluation domain/condition; DV = Raw & Normalized WER, CER, repetition/hallucination rate, RTF, peak inference VRAM.
- **Evaluation:** Compute per-split metrics + 95% paired bootstrap CIs + qualitative error taxonomy (diglossia, suffix errors, script/punctuation mismatch).
- **Expected Artifacts:** `results/e1_zeroshot/{split}_predictions.jsonl`, `results/e1_zeroshot/metrics.json`.

### E2: LoRA Fine-Tuning (Tests RQ2, RQ3, RQ5, RQ6)
- **Objective:** Measure Tamil adaptation quality and resource efficiency using LoRA on `whisper-small`.
- **Datasets:** Kathbath `tamil` `train` (100%, verified speaker-disjoint from `test_unknown` and FLEURS); early stopping / checkpoint selection on speaker-audited `valid`.
- **Training Configuration (Default Anchor, refined if E7 identifies better settings):**
  - `peft.LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "v_proj"], bias="none")`
  - Optimizer: `AdamW` ($\beta_1=0.9, \beta_2=0.999$, `weight_decay=0.01`), `lr=3e-4` (cosine schedule, 10% linear warmup), `fp16=True`, `gradient_checkpointing=True` + `enable_input_require_grads()`, `per_device_train_batch_size=16`, `gradient_accumulation_steps=2` (effective batch = `32`), `3` epochs (or matched step budget logged clearly).
- **Variables:** IV = LoRA adaptation vs. E1 & E3; Controlled = dataset, preprocessing, effective batch size `32`, seed; DV = WER, CER, trainable params, peak VRAM, wall-clock time, adapter disk MB.
- **Evaluation:** Evaluate best validation checkpoint on Kathbath `test_known`, `test_unknown` (clean & noisy), and FLEURS `ta_in` `test`. Also test **merged** (`merge_and_unload()`) vs. **unmerged** inference parity.
- **Expected Artifacts:** `checkpoints/e2_lora/adapter_model.safetensors` (~7 MB), `results/e2_lora/metrics.json`, `results/e2_lora/{split}_predictions.jsonl`, `logs/e2_train_stats.json`.

### E3: Full-Model Fine-Tuning (Tests RQ2, RQ3, RQ5, RQ6)
- **Objective:** Establish the full-capacity fine-tuning benchmark on the identical training/validation data for direct empirical comparison against LoRA (E2).
- **Datasets:** Identical to E2.
- **Training Configuration:**
  - All `240.58M` trainable parameters updated (`enc_pos_emb` sinusoidal fixed).
  - Optimizer: `AdamW`, `lr=1e-5` (canonical Whisper FT LR from `fine-tune-whisper.md`), cosine decay, 10% linear warmup, `weight_decay=0.01`, `fp16=True`, `gradient_checkpointing=True`, `per_device_train_batch_size=8`, `gradient_accumulation_steps=4` (effective batch = `32` to match E2), `save_total_limit=1`, `3` epochs.
- **Variables:** IV = Full FT vs. E2 (LoRA) and E1; Controlled = dataset, effective batch size `32`, seed, evaluation protocol; DV = WER, CER, peak VRAM, wall-clock time, checkpoint disk MB.
- **Evaluation:** Identical test suite to E2 + paired bootstrap significance test ($\Delta\text{WER} = \text{WER}_{\text{LoRA}} - \text{WER}_{\text{Full}}$).
- **Expected Artifacts:** `checkpoints/e3_full_ft/` (model weights only after stripping optimizer states), `results/e3_full_ft/metrics.json`, `results/e3_full_ft/{split}_predictions.jsonl`.

### E4: Training Data Efficiency Curve (Tests RQ4)
- **Objective:** Quantify how Tamil WER/CER scales across `10%`, `25%`, `50%`, and `100%` of training data for LoRA vs. Full FT.
- **Datasets:** Nested, speaker-stratified subsets of Kathbath `train`:
  $$D_{10\%} \subset D_{25\%} \subset D_{50\%} \subset D_{100\%}$$
  Stratified by `speaker_id` and `gender` so low-data fractions do not collapse to a handful of speakers; exact hours, utterance counts, and unique speaker counts logged per slice.
- **Training Configuration:**
  - Run **LoRA** at `{10%, 25%, 50%, 100%}` using E2 config; run **Full FT** at `{10%, 50%, 100%}` (and `25%` if Kaggle T4 quota permits—see `compute_budget.md`).
  - *Step-budget control:* Train for fixed `3` epochs per subset (matching realistic data-proportional compute) AND record total optimizer steps; for `10%`, optionally inspect whether extra epochs (`6` epochs) change the low-data conclusion.
- **Variables:** IV = Training data fraction × Method; DV = Kathbath `test_unknown` WER/CER, FLEURS `test` WER/CER, compute hours.
- **Expected Artifacts:** `results/e4_data_efficiency/scaling_curve.csv`, predictions per `(method, pct)`.

### E5: Noise Robustness Evaluation (Tests RQ6)
- **Objective:** Measure robustness to both authentic crowdsourced noise and controlled additive signal-to-noise degradation.
- **Datasets:**
  1. **Natural Noise:** Kathbath `test_known` (noisy) and `test_unknown` (noisy / Kathbath-Hard).
  2. **Controlled Synthetic Noise:** Clean Kathbath `test_unknown` and FLEURS `ta_in` `test` augmented deterministically at $\text{SNR} \in \{\text{clean}, 20\text{ dB}, 10\text{ dB}, 5\text{ dB}, 0\text{ dB}\}$ using seeded noise profiles (stationary white/pink noise + real ambient background noise such as MUSAN/ESC-50 café/traffic samples if licensed and available, kept strictly in evaluation).
- **Training Configuration:** Inference-only evaluation of E1 (Zero-shot), E2 (LoRA-100%), and E3 (Full-FT-100%)—no training on noisy test data.
- **Variables:** IV = Noise condition / SNR level × Model; DV = WER, CER, absolute & relative $\Delta_{\text{noise}}$.
- **Expected Artifacts:** `results/e5_noise/snr_curve.csv`, `results/e5_noise/natural_noisy_metrics.json`.

### E6: Speaker & Gender Generalization (Tests RQ5)
- **Objective:** Measure speaker memorization vs. unseen-speaker generalization and gender parity across models.
- **Datasets:** Kathbath `test_known` (20 speakers seen in train) vs. Kathbath `test_unknown` (20 completely unseen speakers), each stratified by `gender` (`male` vs. `female`).
- **Training Configuration:** Inference-only evaluation of E1, E2, E3 (and E4 subsets if desired to test whether more training data narrows $\Delta_{\text{spk}}$).
- **Variables:** IV = Speaker familiarity (`known` vs. `unknown`) × Gender (`male` vs. `female`) × Model; DV = WER, CER, speaker gap $\Delta_{\text{spk}} = \text{WER}_{\text{unknown}} - \text{WER}_{\text{known}}$, gender gap $\Delta_{\text{gender}}$.
- **Expected Artifacts:** `results/e6_speaker_gen/speaker_breakdown.csv`, per-speaker WER distribution plot/table.

### E7: LoRA Hyperparameter Ablation (Tests RQ3)
- **Objective:** Identify sensitivity of Tamil ASR accuracy and parameter count to LoRA hyperparameters using a **one-factor-at-a-time (OFAT)** sweep on a fixed `25%` Kathbath training subset (keeping compute feasible on T4) evaluated on `valid` and `test_unknown`.
- **Sweep Grid (Anchor: `r=16, alpha=32, dropout=0.05, lr=3e-4, targets=["q_proj","v_proj"]`):**
  1. **Rank $r$** (scaling $\alpha = 2r$ proportionally): $r \in \{4, 8, 16, 32\}$
  2. **Alpha scaling** (at fixed $r=16$): $\alpha \in \{16, 32, 64\}$ (i.e., scaling factor $\alpha/r \in \{1, 2, 4\}$)
  3. **Dropout** (at $r=16, \alpha=32$): $p \in \{0.0, 0.05, 0.10\}$
  4. **Learning rate** (at $r=16, \alpha=32$): $\eta \in \{1\times10^{-4}, 3\times10^{-4}, 1\times10^{-3}\}$
  5. **Target module scope** (optional diagnostic at $r=16$): `["q_proj","v_proj"]` vs. `["q_proj","k_proj","v_proj","out_proj"]`
- **Variables:** IV = Single varied LoRA hyperparameter; Controlled = 25% data slice, seed, effective batch size `32`; DV = Validation & `test_unknown` WER/CER, trainable params, convergence stability.
- **Expected Artifacts:** `results/e7_ablation/ablation_table.csv`, training loss/WER curves.

---

## 3. Experiment Matrix

| Exp ID | Name | Model / Regime | Train Data | Primary Eval Splits | Key Metrics | RQs Tested | Est. T4 Runs |
|---|---|---|---|---|---|---|---|
| **E1** | Zero-shot Baseline | `whisper-small` (frozen) | None | KB `valid`, `test_known`, `test_unknown` (clean/noisy), FLEURS `test` | Raw/Norm WER, CER, RTF, hallucination % | RQ1, RQ2 | 1 eval (~15m) |
| **E2** | LoRA Fine-Tuning | `whisper-small` + LoRA (`r=16, α=32`) | KB `train` (100%) | KB `test_known`, `test_unknown`, FLEURS `test` | Norm WER, CER, VRAM, time, MB, params | RQ2, RQ3, RQ5, RQ6 | 1 train + eval |
| **E3** | Full Fine-Tuning | `whisper-small` (all 240.58M) | KB `train` (100%) | KB `test_known`, `test_unknown`, FLEURS `test` | Norm WER, CER, VRAM, time, MB, CI vs E2 | RQ2, RQ3, RQ5, RQ6 | 1 train + eval |
| **E4** | Data Efficiency | LoRA & Full FT | KB `{10%, 25%, 50%, 100%}` | KB `test_unknown`, FLEURS `test` | WER/CER scaling curve vs hours & speakers | RQ4 | 6–7 runs (incl. E2/E3) |
| **E5** | Noise Robustness | E1, E2, E3 checkpoints | None (eval only) | KB noisy splits + synthetic SNR `{20,10,5,0} dB` | WER, CER, $\Delta_{\text{noise}}$ across SNRs | RQ6 | 3 eval sweeps |
| **E6** | Speaker Generalization | E1, E2, E3 checkpoints | None (eval only) | KB `test_known` vs `test_unknown` × Gender | WER, CER, $\Delta_{\text{spk}}$, $\Delta_{\text{gender}}$ | RQ5 | 3 eval breakdowns |
| **E7** | LoRA Ablation | LoRA OFAT (`r, α, dropout, lr, targets`) | KB `train` (25%) | KB `valid`, `test_unknown` | Val/Test WER, CER, param count | RQ3 | ~10 short runs |

---

## 4. Evaluation Methodology & Tamil Text Normalization (Interview-Defensible Protocol)

### 4.1 Primary Metrics
1. **Word Error Rate (WER):**
   $$\text{WER} = \frac{S + D + I}{N_{\text{ref}}} \times 100\%$$
   where $S, D, I$ are word-level substitutions, deletions, and insertions via minimum edit distance (`jiwer`), and $N_{\text{ref}}$ is reference word count.
2. **Character Error Rate (CER):**
   Computed identically at the **Unicode codepoint / character level** (excluding leading/trailing spaces, preserving word-internal spaces as boundaries).
   - *Why both?* Because Tamil is agglutinative, a single case suffix error (e.g., *வீட்டில்* vs *வீட்டுக்கு*) produces 100% WER on that word even if 70% of the characters are correct. CER reveals partial acoustic correctness while WER measures lexical/morphological exactness.
3. **Statistical Significance:** Report **paired bootstrap 95% confidence intervals** (1,000 resamples over test utterances) when comparing E1 vs. E2 vs. E3 so small WER differences are not over-interpreted.

### 4.2 Dual-Storage & Tamil Normalization Rules
**Rule 1 — Never overwrite raw outputs:** Every evaluation JSONL file stores four text fields per utterance:
`raw_reference`, `raw_prediction`, `norm_reference`, `norm_prediction`, and we report **both** Raw Metrics (only for datasets with punctuation like FLEURS `raw_transcription`) and Normalized Metrics (primary cross-dataset metric).

**Rule 2 — Deterministic Tamil Normalization Pipeline (`normalize_tamil_text`):**
1. **Unicode Canonicalization (`NFC`):** Apply `unicodedata.normalize("NFC", text)`. This guarantees equivalent Tamil sequences (e.g., `ஒ + ள` `U+0B92 U+0BD7` vs. precomposed `ஔ` `U+0B94`, or multi-part vowel signs) share one canonical codepoint representation.
2. **Invisible Control Character Removal:** Strip zero-width spaces/joiners (`\u200b`, `\u200c`, `\u200d`, `\ufeff`) that arise from web copy-paste and do not represent phonetic Tamil distinctions.
3. **Punctuation Stripping:** Remove ASCII and Unicode punctuation (`. , ! ? ; : " ' ( ) [ ] { } - – — / । ॥ …`) and replace with space. *Rationale:* Kathbath `text` lacks punctuation while zero-shot Whisper predicts punctuation; evaluating without punctuation stripping penalizes zero-shot Whisper for punctuation differences rather than speech recognition errors.
4. **Whitespace Normalization:** Collapse any run of whitespace (`\s+`) to a single ASCII space and `.strip()`.
5. **What We Explicitly Do NOT Normalize Away:**
   - **Geminate consonants & vowel length:** Never collapse repeated Tamil characters (e.g., `க்க` vs `க`, `ப்ப` vs `ப`, `அ` vs `ஆ`)—these are phonemic contrasts in Tamil (`படம்` "picture" vs. `பட்டம்` "degree/kite").
   - **Grantha vs. Native Tamil letters:** Do not replace `ஜ, ஷ, ஸ, ஹ` with `ச, ட` (preserves loanword spelling accuracy).
   - **Colloquial vs. Literary forms:** Do not rewrite spoken endings (e.g., `-இச்சு` vs `-இயது`)—preserve true diglossic errors for error analysis.
   - **Code-switching / Numerals:** Log utterances containing Latin script (`[A-Za-z]`) or Arabic digits (`[0-9]`) as a tagged diagnostic slice rather than silently deleting them; use `raw_transcription` vs `transcription` on FLEURS to quantify numeral formatting effects.
   - **Whisper Repetition Hallucinations:** Detect abnormal n-gram loops (e.g., same phrase repeated >3×) and log a `hallucination_rate` metric separately rather than masking them in post-processing.

### 4.3 Per-Condition Reporting
Every model checkpoint is summarized in a stratified report covering:
- In-domain clean (`Kathbath test_known`, `Kathbath test_unknown`)
- In-domain naturally noisy (`Kathbath-Hard test_known`, `test_unknown`)
- Synthetic SNR curve (`20, 10, 5, 0 dB`)
- Speaker gender (`Male` vs. `Female`)
- Out-of-domain (`FLEURS ta_in test`)
- Utterance duration buckets (`<3s`, `3–10s`, `>10s`)

---

## 5. Proposed Repository Architecture (Phase 2+ Blueprint)

```text
IndicSpeech/
├── README.md                        # Project overview, key findings, quickstart
├── pyproject.toml                   # Python dependencies & dev tooling (pinned)
├── .env.example                     # HF_TOKEN placeholder (never commit secrets)
├── configs/
│   ├── base_whisper_small.yaml      # Model, tokenizer, preprocessing defaults
│   ├── lora_default.yaml            # E2 LoRA config (r=16, alpha=32, lr=3e-4)
│   ├── full_ft_default.yaml         # E3 Full FT config (lr=1e-5, grad_ckpt=true)
│   └── eval_protocol.yaml           # Decoding, SNR sweep, bootstrap settings
├── docs/                            # Phase 1 research & design artifacts (current)
│   ├── research_problem.md
│   ├── literature_review.md
│   ├── dataset_analysis.md
│   ├── experimental_design.md
│   ├── compute_budget.md
│   └── risks_and_limitations.md
├── src/
│   └── indicspeech/
│       ├── __init__.py
│       ├── data/
│       │   ├── loader.py            # HF / Vistaar dataset loading & caching
│       │   ├── splits.py            # Speaker-disjoint validation & E4 subsets
│       │   ├── preprocessing.py     # 16kHz resampling, Mel feature extraction
│       │   └── noise.py             # Deterministic seeded SNR augmentation
│       ├── text/
│       │   └── tamil_normalizer.py  # NFC, punctuation, zero-width & diagnostics
│       ├── modeling/
│       │   ├── whisper_factory.py   # Load base Whisper-small + LoRA / Full FT
│       │   └── collator.py          # DataCollatorSpeechSeq2SeqWithPadding
│       ├── training/
│       │   └── trainer.py           # Seq2SeqTrainer wrapper + VRAM/time callbacks
│       └── evaluation/
│           ├── evaluator.py         # Batched generation + raw/norm JSONL export
│           ├── metrics.py           # WER, CER, hallucination rate, bootstrap CI
│           └── error_analysis.py    # Stratified slices (gender, speaker, length)
├── scripts/
│   ├── inspect_data.py              # Speaker overlap, duration & token-length audit
│   ├── run_eval.py                  # Unified CLI for E1, E5, E6 evaluation
│   └── run_train.py                 # Unified CLI for E2, E3, E4, E7 training
├── notebooks/
│   └── kaggle_runner.ipynb          # Thin Kaggle T4 orchestration wrapper
├── app/
│   └── app.py                       # Phase 4 Tamil ASR Gradio/FastAPI web demo
├── tests/
│   ├── test_tamil_normalizer.py     # Unit tests for NFC, geminates, punctuation
│   ├── test_splits_leakage.py       # Unit tests asserting 0 speaker overlap
│   ├── test_metrics.py              # Unit tests for WER/CER & bootstrap CI
│   └── test_collator_shapes.py      # Tensor shape & -100 label masking checks
└── results/                         # Tracked lightweight JSON/CSV metrics only
```
