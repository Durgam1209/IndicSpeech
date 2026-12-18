# IndicSpeech — Research Problem, Questions, and Hypotheses

## 1. Project Configuration

| Parameter | Choice / Constraint |
|---|---|
| **Project Name** | IndicSpeech |
| **Research Focus** | Tamil (`ta`) Automatic Speech Recognition (ASR) |
| **Base Model** | `openai/whisper-small` (`241,734,912` total params; `240,582,912` trainable in full FT) |
| **Adaptation Methods** | 1. LoRA-based Parameter-Efficient Fine-Tuning (`peft`)<br>2. Full-Model Fine-Tuning (`Seq2SeqTrainer`) |
| **Primary Compute** | Kaggle 1× NVIDIA T4 GPU (16 GB GDDR6 VRAM, FP16 Tensor Cores, ~30 hrs/week quota) |
| **Local Environment** | Lightweight code development, unit tests, data inspection, and demo app prototyping |
| **Target Outcomes** | 1. Reproducible ML/DL research repository<br>2. Rigorous comparative fine-tuning study (LoRA vs. Full FT)<br>3. Working Tamil speech transcription application |

---

## 2. Research Problem Statement

Pretrained multilingual ASR models such as `openai/whisper-small` were trained on 680,000 hours of weakly supervised web audio, of which approximately **136 hours** were Tamil (Radford et al., 2022). While this gives Whisper non-trivial zero-shot capability in Tamil (`35.2%` WER on FLEURS and `28.7%` WER on Common Voice 9 for `whisper-small`), its zero-shot accuracy lags significantly behind high-resource languages due to Tamil's relatively small pretraining share, agglutinative morphology, diglossia, and acoustic/speaker mismatch.

Full fine-tuning of `whisper-small` updates ~240.58M parameters, requiring FP32 optimizer states (`AdamW` first and second moments), FP32 master weights, and full gradient buffers—creating memory pressure on 16 GB GPUs, producing ~1–3 GB checkpoints, and risking catastrophic forgetting of Whisper's general multilingual acoustic representations.

**Core Empirical Question:**
> Can Low-Rank Adaptation (LoRA) applied to `openai/whisper-small` match or approach full-model fine-tuning on Tamil ASR quality (WER/CER) across seen speakers, unseen speakers, noisy conditions, and out-of-domain speech—while drastically reducing trainable parameters, peak GPU VRAM, training wall-clock time, and checkpoint storage on a Kaggle NVIDIA T4 GPU?

**Methodological Stance:** We do **not** assume LoRA will outperform or even equal full fine-tuning. In low-to-medium resource settings or when adapting both acoustic representations and a new script/tokenizer distribution, full fine-tuning has higher effective capacity, whereas LoRA acts as a low-rank structural regularizer. We treat the performance-efficiency frontier as an empirical question to be measured across controlled experiments.

---

## 3. Tamil-Specific Linguistic & ASR Challenges (Implementation Relevance)

Understanding Tamil structure directly informs tokenizer behavior, loss scaling, and text normalization in Phase 2+:

1. **Agglutinative Morphology & Vocabulary Explosion:**
   - Tamil stacks tense, aspect, mood, case, and person/number/gender suffixes onto stems (e.g., *படிக்கவில்லை* / *படித்துக்கொண்டிருக்கிறேன்*). In Kathbath Tamil alone, 185.1 hours yield **171,000 unique words** (compared to 54k in Hindi for 150.2 hours; Javed et al., 2022).
   - *Engineering consequence:* A single vowel-sign (*uyirmey*) or suffix character error marks the entire word wrong in **Word Error Rate (WER)** (`100%` word error on that token). Therefore, **Character Error Rate (CER)** is mandatory alongside WER to distinguish near-miss inflectional errors from total acoustic hallucinations.
2. **Diglossia (Literary vs. Spoken Tamil):**
   - Tamil exhibits strong diglossia between formal written *Senthamizh* (used in news, books, and Wikipedia) and colloquial spoken *Kodunthamizh* (Prasanna & Arora, 2023; Nanmalar et al., 2024).
   - *Engineering consequence:* Datasets like Kathbath and FLEURS primarily reflect **read speech** from written prompts, whereas real-world users of a transcription app often speak colloquially. We must explicitly separate read in-domain vs. read cross-domain evaluation and acknowledge spoken-Tamil generalization as a boundary condition.
3. **Tamil Abugida Unicode & Subword Tokenization:**
   - Tamil script consists of 12 vowels (*uyir*), 18 consonants (*mey*), 216 compound consonant-vowel combinations (*uyirmey*), the *pulli* (`்`, `U+0BCD`) virama, *aytham* (`ஃ`), and Grantha letters (`ஜ, ஷ, ஸ, ஹ, க்ஷ`).
   - *Engineering consequence:* Whisper's byte-level BPE tokenizer (`vocab_size = 51865`) splits Tamil Unicode characters into multiple UTF-8 byte/subword tokens, increasing target sequence length `L_tgt` relative to English. We must verify `max_target_positions = 448` is never silently exceeded and canonicalize Unicode (`NFC`) without collapsing meaningful geminate consonants (e.g., `க்க` vs `க`, `த்த` vs `த`).
4. **Domain, Speaker, and Noise Sensitivity:**
   - Crowdsourced Indian ASR corpora often exhibit speaker-count gender imbalances (e.g., Kathbath Tamil train has 106 male speakers contributing 80h vs. 32 female speakers contributing 92h) and background environmental noise (traffic, fans, mobile microphones).
   - *Engineering consequence:* Evaluation must stratify by seen vs. unseen speakers, speaker gender, clean vs. noisy audio, and out-of-domain corpora (FLEURS).

---

## 4. Research Questions and Hypotheses

### RQ1: Zero-Shot Baseline Performance
- **Question:** How well does pretrained multilingual `openai/whisper-small` perform on Tamil speech without task-specific adaptation?
- **Hypothesis ($H_1$):** Zero-shot `openai/whisper-small` (prompted with `<|ta|><|transcribe|>`) achieves usable but suboptimal transcription quality, with substantially higher WER/CER on crowdsourced noisy/in-domain Tamil (Kathbath) than on clean Wikipedia read speech (FLEURS), and frequent morphological suffix errors driven by limited Tamil pretraining (~136h) and byte-level BPE fragmentation.
- **Independent Variable:** Evaluation condition / dataset domain (Kathbath clean `test_known`, Kathbath clean `test_unknown`, Kathbath noisy, FLEURS `ta_in` `test`).
- **Dependent Variables:** WER (%), CER (%), failure/hallucination rate (repeated token loops), inference latency / RTF.
- **Experiment Required:** **E1** (Zero-shot `openai/whisper-small` baseline).
- **Confounding Factors:**
  - Whisper's output includes punctuation and formatting, whereas Kathbath ground-truth transcripts are normalized and punctuation-free (`n2w`); comparing raw vs. normalized text is essential to isolate genuine recognition errors from formatting mismatches.
  - Potential minor lexical overlap between web-crawled Wikipedia text and FLEURS prompts.

### RQ2: Impact of Tamil-Specific Fine-Tuning
- **Question:** Does fine-tuning `openai/whisper-small` on Tamil speech (Kathbath) significantly improve transcription quality over the zero-shot baseline, both in-domain and out-of-domain?
- **Hypothesis ($H_1$):** Fine-tuning on Kathbath Tamil substantially reduces WER and CER on both in-domain Kathbath test splits and out-of-domain FLEURS `ta_in` `test` compared to zero-shot `whisper-small` (E1), with larger relative gains in-domain than out-of-domain due to acoustic and lexical adaptation.
- **Independent Variable:** Model adaptation state (Zero-shot E1 vs. LoRA E2 vs. Full FT E3).
- **Dependent Variables:** Normalized and raw WER (%), CER (%), paired bootstrap 95% confidence intervals over utterances.
- **Experiments Required:** **E1**, **E2**, **E3**.
- **Confounding Factors:**
  - Adaptation may cause the model to overfit Kathbath's transcription style (e.g., stripping punctuation or learning `n2w` number spelling), artificially inflating gains on Kathbath while hurting raw-punctuated metrics on FLEURS.
  - Hyperparameter sensitivity (suboptimal learning rate or early stopping on validation loss vs. validation WER).

### RQ3: LoRA vs. Full Fine-Tuning Trade-Offs
- **Question:** How does LoRA compare with full-model fine-tuning in WER, CER, wall-clock training time, peak GPU VRAM, trainable parameter count, and artifact storage?
- **Hypothesis ($H_1$):** LoRA (`r = 16`, targeting attention projections) reduces trainable parameters by >98% (from ~240.58M to ~1.77M–3.54M), lowers peak training VRAM and checkpoint disk footprint by >95%, and trains faster per epoch on a T4 GPU, while achieving comparable (within a small margin) or slightly worse in-domain WER/CER than full fine-tuning—potentially retaining better out-of-domain robustness due to frozen backbone weights.
- **Independent Variable:** Fine-tuning regime (`LoRA` vs. `Full FT`, holding dataset, preprocessing, effective batch size, and evaluation pipeline fixed; tuning each method's optimal LR independently).
- **Dependent Variables:**
  - *Quality:* In-domain WER/CER, out-of-domain FLEURS WER/CER.
  - *Efficiency:* Trainable parameter count (% of total), peak CUDA memory (`torch.cuda.max_memory_allocated()`), step time & total training hours, checkpoint size (MB).
- **Experiments Required:** **E2**, **E3**, **E7** (to ensure LoRA is fairly tuned rather than handicapped by a poor LR/rank).
- **Confounding Factors:**
  - Using the same learning rate for LoRA and Full FT is invalid (LoRA typically needs ~10×–30× higher LR than Full FT, e.g., `1e-4`–`3e-4` vs. `1e-5`); each must use its appropriate LR regime.
  - Gradient checkpointing trades ~20–30% extra compute time for lower VRAM; both runs must log whether gradient checkpointing and effective batch size are matched.

### RQ4: Training Data Efficiency
- **Question:** How does the amount of Tamil training data (10%, 25%, 50%, 100%) affect recognition accuracy for LoRA vs. full fine-tuning?
- **Hypothesis ($H_1$):** WER and CER decrease monotonically with increasing Tamil training hours following diminishing marginal returns; in low-data regimes (10%–25%), LoRA will generalize as well as or better than full fine-tuning because low-rank updates constrain overfitting, whereas at 100% scale full fine-tuning's extra capacity may yield lower in-domain WER.
- **Independent Variable:** Training data fraction (`10%`, `25%`, `50%`, `100%` of Kathbath Tamil `train`, sampled cleanly) crossed with adaptation method (LoRA vs. Full FT).
- **Dependent Variables:** WER (%) and CER (%) on Kathbath `test_unknown` and FLEURS `test`, plus training hours required.
- **Experiment Required:** **E4** (Data efficiency curve).
- **Confounding Factors:**
  - *Speaker count vs. hour count:* Random utterance sampling vs. speaker-stratified sampling can confound data size with speaker diversity. We will fix nested subsets (`10% ⊂ 25% ⊂ 50% ⊂ 100%`) stratified by `speaker_id` and log both utterance count, hours, and unique speaker count per subset.
  - Fixed epoch count vs. fixed optimizer steps (10% trained for 3 epochs has 10× fewer updates than 100% for 3 epochs; we must control or analyze epoch vs. step budgets).

### RQ5: Speaker Generalization (Seen vs. Unseen Speakers & Gender)
- **Question:** How well do zero-shot, LoRA, and full fine-tuned models generalize to unseen speakers (`test_unknown`) compared with speakers seen during training (`test_known`), and across speaker gender?
- **Hypothesis ($H_1$):** Both fine-tuned models will show a measurable generalization gap ($\text{WER}_{\text{unknown}} > \text{WER}_{\text{known}}$), with full fine-tuning exhibiting a slightly larger known-vs-unknown gap if it memorizes speaker-specific acoustic idiosyncrasies, and higher WER on female speakers if training speaker diversity is skewed (consistent with IndicSUPERB's prior observation of fewer unique female speakers in Kathbath Tamil).
- **Independent Variable:** Speaker split (`test_known` vs. `test_unknown`), speaker gender (`male` vs. `female`), and model regime (E1, E2, E3).
- **Dependent Variables:** WER (%), CER (%), and generalization gap $\Delta_{\text{spk}} = \text{WER}_{\text{unknown}} - \text{WER}_{\text{known}}$.
- **Experiment Required:** **E6** (Speaker generalization analysis).
- **Confounding Factors:**
  - Utterance length, lexical difficulty, or SNR differences between `test_known` and `test_unknown` speakers; we must verify speaker-disjointness strictly by `speaker_id` and report summary audio duration/utterance stats per split.

### RQ6: Robustness to Background Noise
- **Question:** How robust are zero-shot, LoRA, and full fine-tuned Whisper-small models to natural background noise (Kathbath-Hard/Noisy) and controlled SNR degradation?
- **Hypothesis ($H_1$):** Performance degrades monotonically as SNR drops from clean to 0 dB and on Kathbath-Hard naturally noisy audio; fine-tuning improves absolute WER under mild/moderate noise relative to zero-shot due to Tamil linguistic priors, while full fine-tuning of the convolutional/encoder stack may adapt more strongly to in-domain noise profiles than attention-only LoRA (or conversely suffer worse degradation under unseen noise types).
- **Independent Variable:** Acoustic condition — (a) Clean vs. Naturally Noisy (`Kathbath` vs. `Kathbath-Hard`), and (b) Synthetic additive noise at $\text{SNR} \in \{\text{clean}, 20, 10, 5, 0\}\text{ dB}$; crossed with model (E1, E2, E3).
- **Dependent Variables:** WER (%), CER (%), absolute degradation $\Delta_{\text{noise}} = \text{WER}_{\text{noisy}} - \text{WER}_{\text{clean}}$, and relative degradation $\Delta_{\text{noise}} / \text{WER}_{\text{clean}}$.
- **Experiment Required:** **E5** (Noise robustness evaluation).
- **Confounding Factors:**
  - Kathbath-Hard consists of clips rejected during human verification, which may include clipping, truncation, or unintelligible speech in addition to background noise—making synthetic controlled-SNR sweeps on clean clips necessary to isolate pure additive noise sensitivity.

---

## 5. Research Questions and Hypotheses Summary Table

| ID | Research Question (Short) | Hypothesis ($H_1$) | Independent Variable(s) | Dependent Variable(s) | Experiments | Key Confounders |
|---|---|---|---|---|---|---|
| **RQ1** | Zero-shot Whisper-small performance on Tamil? | Usable baseline, but high WER/CER on noisy/in-domain Tamil due to ~136h pretraining share and BPE fragmentation. | Evaluation split / domain (Kathbath clean/noisy, FLEURS `ta_in`) | WER, CER, hallucination rate, RTF | **E1** | Punctuation & `n2w` formatting mismatch vs. true speech errors |
| **RQ2** | Does Tamil fine-tuning improve transcription quality? | Both LoRA and Full FT substantially beat E1 in-domain and out-of-domain, with larger relative gains in-domain. | Adaptation state (Zero-shot, LoRA, Full FT) | Normalized & raw WER, CER, 95% bootstrap CI | **E1, E2, E3** | Overfitting to Kathbath normalization/punctuation style |
| **RQ3** | LoRA vs. Full FT accuracy and resource trade-offs? | LoRA cuts trainable params >98% and VRAM/storage substantially while approaching Full FT WER/CER. | Method (LoRA vs. Full FT) at tuned per-method LRs | WER, CER, trainable params, peak VRAM, wall time, MB size | **E2, E3, E7** | Unmatched LR sensitivity; gradient checkpointing compute overhead |
| **RQ4** | Effect of Tamil training data scale (10%–100%)? | Error drops monotonically with diminishing returns; LoRA resists overfitting better at 10%–25%. | Data fraction (`10%, 25%, 50%, 100%`) × Method | WER, CER, training duration | **E4** | Speaker diversity vs. audio hours; epoch vs. total step budget |
| **RQ5** | Generalization to unseen speakers (`test_unknown`) & gender? | $\text{WER}_{\text{unknown}} > \text{WER}_{\text{known}}$; potential gender disparity reflecting train speaker count skew. | Speaker split (`known` vs `unknown`), gender × Method | WER, CER, $\Delta_{\text{spk}}$ | **E6** | Lexical/SNR differences across speaker pools; train-valid leakage |
| **RQ6** | Robustness to natural & synthetic background noise? | Monotonic WER/CER degradation with lower SNR; fine-tuned Tamil priors beat E1, with encoder/LoRA trade-offs. | Natural noisy split; synthetic SNR `{clean, 20, 10, 5, 0} dB` | WER, CER, $\Delta_{\text{noise}}$ | **E5** | Non-additive artifacts (clipping/truncation) in rejected noisy clips |
