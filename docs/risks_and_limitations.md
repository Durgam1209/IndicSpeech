# IndicSpeech — Risks, Mitigations & Limitations

---

## 1. Data & Split Risks

| Risk | Severity | Evidence / Context | Concrete Mitigation |
|---|---|---|---|
| **HF Kathbath omits `test_known` & `test_unknown`** | High | HF `ai4bharat/Kathbath` (`tamil`) exposes only `train` (95,762) and `valid` (2,770); `test_known` & `test_unknown` (clean & noisy) are hosted on IndicSUPERB/Vistaar URLs. | Fetch official `test_known`/`test_unknown` (clean & noisy) via AI4Bharat IndicSUPERB/Vistaar benchmarks; if unavailable, construct a programmatic `GroupShuffleSplit` on `speaker_id` from Kathbath and verify `0%` speaker overlap. |
| **Speaker overlap between Kathbath `valid` and `test_known`** | Medium | IndicSUPERB paper explicitly notes some speakers in `test_known` also appear in `valid`. | Never use `valid` as an "unseen-speaker" proxy; strictly separate `test_known` (speaker-seen) and `test_unknown` (speaker-disjoint, verified by `speaker_id` intersection = ∅). |
| **Speaker gender imbalance in Kathbath Tamil** | Medium | Kathbath Tamil `train` has 106 male speakers (80h) vs. only 32 female speakers (92h), and IndicSUPERB Table 11 showed 7.1% M vs. 16.7% F WER on `test_unknown`. | Stratify E4 data subsets by `speaker_id` and `gender`; always report gender-stratified WER/CER in E6 rather than aggregate averages alone. |
| **Gated Hugging Face dataset authentication** | Low | `ai4bharat/Kathbath` and `ai4bharat/IndicVoices` have `gated: auto`. | Accept dataset license terms on HF once and pass `HF_TOKEN` via Kaggle Secrets / `.env` (never committed to Git). |
| **IndicVoices storage overflow on Kaggle** | High | `ai4bharat/IndicVoices` Tamil is `85.19 GB` download (`422,963` rows), exceeding Kaggle disk limits. | Do not use IndicVoices for Phase 2–3 training; keep Kathbath (`21.41 GB` in `/tmp`) + FLEURS (`2.76 GB`) and optionally stream IndicVoices `valid` (`553 MB`) only as a future spontaneous-speech test. |

---

## 2. Data Leakage & Contamination Risks

| Risk | Severity | Evidence / Context | Concrete Mitigation |
|---|---|---|---|
| **Lexical overlap between Kathbath `train` and FLEURS `test`** | Medium | Both corpora contain Wikipedia-derived or encyclopedia-style Tamil sentences. | Run an automated transcript overlap audit in Phase 2 (exact normalized match + 5-gram Jaccard) and report both full FLEURS `test` and de-duplicated FLEURS `test`. |
| **Whisper pretraining web contamination** | Medium | `openai/whisper-small` trained on 680k hrs of web audio (pre-Sep 2022). While FLEURS was an official zero-shot benchmark and Kathbath was released Aug 2022, public Wikipedia text could overlap web transcripts. | Avoid Common Voice Tamil as primary test set (higher web-mirror risk); treat zero-shot E1 vs. fine-tuned E2/E3 deltas alongside Kathbath `test_unknown` (guaranteed unseen mobile recordings). |
| **Validation leakage via normalization tuning** | Low | Tuning text normalization rules after inspecting test errors can overfit evaluation metrics. | Lock `tamil_normalizer.py` rules on `train`/`valid` *before* evaluating `test_unknown` and FLEURS `test`; store raw and normalized predictions side-by-side. |

---

## 3. Linguistic & Modeling Risks

| Risk | Severity | Evidence / Context | Concrete Mitigation |
|---|---|---|---|
| **Tamil diglossia gap (Read vs. Spoken Tamil)** | High | Kathbath and FLEURS are read speech from written prompts; real-world app users speak colloquial *Kodunthamizh* (Prasanna & Arora, 2023). | Explicitly scope research claims to read Tamil ASR + noisy acoustic robustness; document colloquial Tamil as a deployment limitation in the app README and qualitative error analysis. |
| **Whisper BPE token length inflation** | Medium | Whisper's byte-level BPE tokenizer splits Tamil Unicode script into longer token sequences than English (`max_target_positions = 448`). | Measure `max` and `99th percentile` tokenized label length in Phase 2 `inspect_data.py`; filter or log any clips exceeding safe token bounds rather than silently truncating transcripts. |
| **Over-normalization hiding real errors** | Medium | Collapsing Tamil characters or rewriting numerals/Grantha letters would erase genuine phonemic/geminate mistakes. | Restrict normalization to `NFC`, zero-width control chars, punctuation, and whitespace; preserve geminates, vowel length, and Grantha letters. |
| **Autoregressive decoding repetition loops** | Medium | Whisper occasionally enters infinite token repetition loops on silent or noisy audio segments. | Log `hallucination_rate` separately and test `no_repeat_ngram_size` / `compression_ratio_threshold` sensitivity cleanly without hiding baseline failures. |
| **Unfair LR comparison between LoRA and Full FT** | High | Full FT uses `lr ≈ 1e-5`, whereas LoRA requires higher LRs (`1e-4`–`3e-4`) to move low-rank adapters from zero initialization. | Tune LoRA's LR/rank/alpha in **E7** on `valid` before running the full E2 vs. E3 head-to-head comparison. |

---

## 4. Compute & Engineering Risks (Kaggle T4)

| Risk | Severity | Evidence / Context | Concrete Mitigation |
|---|---|---|---|
| **FP16 numerical instability on T4** | Medium | T4 (SM 7.5) lacks hardware BF16; FP16 can suffer gradient underflow/overflow (`NaN` loss) with aggressive learning rates. | Use PyTorch `GradScaler` (`fp16=True`), gradient clipping (`max_norm=1.0`), and warmup (`10%`); log loss spikes in E7 LR sweep (`1e-3`). |
| **LoRA + Gradient Checkpointing silent zero-grad bug** | High | Freezing base weights with `gradient_checkpointing=True` disconnects autograd graph unless input embeddings require grads. | Always call `model.enable_input_require_grads()` when combining PEFT/LoRA with `gradient_checkpointing=True`, and write a unit test asserting non-zero LoRA gradients in Phase 2. |
| **Kaggle `/kaggle/working` 19.5 GB disk full** | High | Kathbath download (`21.41 GB`) + Full FT checkpoints (`~2.9 GB` each) easily overflow `/kaggle/working`. | Point `HF_DATASETS_CACHE` to `/tmp`; set `save_total_limit=1`; strip `optimizer.pt` after training; export compact FP16 model / LoRA adapters (`~7 MB`). |
| **CPU bottleneck from on-the-fly `.m4a` decoding** | Medium | Resampling 95k audio files inside the training loop starves the T4 GPU on Kaggle's 2–4 CPU cores. | Measure GPU utilization / step time in Stage 1 smoke test; pre-cache 16 kHz / log-Mel shards in `/tmp` if CPU-bound. |
| **Kaggle 9–12h timeout & 30h/week cap** | Medium | Long 100%-data Full FT runs could hit session timeout or exhaust weekly quota. | Staged execution (`compute_budget.md`), fast 500-sample validation slice during training, and `resume_from_checkpoint` support. |

---

## 5. Scientific & Scope Limitations

1. **Single Backbone Scale (`whisper-small`):** Findings on LoRA vs. Full FT at `241.7M` parameters may differ on `whisper-large-v3` (`1.55B`), where full fine-tuning is much more memory-constrained and LoRA's relative advantage may grow.
2. **Single-Seed Variance:** Due to the 30h/week Kaggle T4 budget, primary 100% training runs (E2, E3) will use one fixed seed (`42`), relying on **paired utterance-level bootstrap confidence intervals** across test utterances rather than 5-seed training variance (multi-seed variance can be checked on the cheaper 10% slice if budget remains).
3. **Kathbath-Hard "Noisy" Definition:** Because Kathbath's noisy split consists of human-verification-rejected clips (which may include clipping or truncated speech alongside background noise), synthetic additive SNR sweeps (**E5b**) are necessary to draw clean conclusions about noise robustness.
4. **Domain Boundary (Read vs. Conversational Tamil):** Fine-tuning on Kathbath improves read Tamil ASR; generalizing to spontaneous multi-speaker conversational Tamil (e.g., *IndicVoices*) remains an explicitly documented next step beyond Phase 1–3.
