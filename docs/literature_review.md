# IndicSpeech — Literature Review

This review separates **published peer-reviewed research and arXiv preprints** from **official engineering guides and software libraries**. Every entry has been verified against primary sources (arXiv metadata/HTML, GitHub repositories, and Hugging Face documentation).

---

## Part A: Published Research & Preprints

### 1. Foundational Architecture & Adaptation

#### 1.1 Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)
- **Authors:** Alec Radford, Jong Wook Kim, Tao Xu, Greg Brockman, Christine McLeavey, Ilya Sutskever
- **Year:** 2022 (arXiv preprint, Dec 2022; ICML 2023)
- **Link:** https://arxiv.org/abs/2212.04356
- **Main Contribution:** Trains encoder-decoder Transformer models on 680,000 hours of weakly supervised multilingual and multitask web audio (~117,000 hours non-English across 96 languages, including **136 hours of Tamil**). Demonstrates strong zero-shot generalization and a log-log power-law scaling trend between language pretraining hours and downstream WER.
- **Relevance to IndicSpeech:** Defines our base model (`openai/whisper-small`, 12 encoder + 12 decoder layers, $d_{\text{model}}=768$). Reports zero-shot `whisper-small` Tamil WER of **35.2%** on FLEURS and **28.7%** on Common Voice 9 (Tables 11 and 13).
- **What We Learn:**
  - Whisper expects 16 kHz audio converted to 80-bin log-Mel spectrograms padded/chunked to 30-second windows (`max_source_positions = 1500` after stride-2 convolution).
  - Pretraining Tamil coverage (136h) is modest relative to English, leaving substantial room for Tamil fine-tuning, especially on regional accents and noisy audio.
  - Whisper natively predicts punctuation and casing/formatting; therefore, text normalization differences must be controlled during evaluation.

#### 1.2 LoRA: Low-Rank Adaptation of Large Language Models
- **Authors:** Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen
- **Year:** 2021 (arXiv preprint, Jun 2021; ICLR 2022)
- **Link:** https://arxiv.org/abs/2106.09685
- **Main Contribution:** Freezes pretrained weights $W_0 \in \mathbb{R}^{d \times k}$ and parameterizes weight updates as a low-rank decomposition $\Delta W = B A$ with $B \in \mathbb{R}^{d \times r}$, $A \in \mathbb{R}^{r \times k}$, $r \ll \min(d, k)$, scaled by $\frac{\alpha}{r}$. Matrix $A$ is randomly initialized (Gaussian/Kaiming) and $B$ is zero-initialized so $\Delta W = 0$ at step 0. After training, $W = W_0 + \frac{\alpha}{r}BA$ can be merged for **zero inference latency overhead**.
- **Relevance to IndicSpeech:** Provides the exact PEFT mechanism evaluated against full fine-tuning on `whisper-small`.
- **What We Learn:**
  - Applying LoRA to attention projection matrices reduces trainable parameters by >98%, cutting optimizer state memory (`AdamW` $m, v$ + FP32 master weights) proportionally.
  - Because `r` and `alpha` interact via $\frac{\alpha}{r}$, tuning learning rate independently of full fine-tuning (typically ~10×–30× higher LR) is critical for a fair empirical comparison.

---

### 2. Parameter-Efficient Adaptation for Whisper & ASR

#### 2.1 LoRA-Whisper: Parameter-Efficient and Extensible Multilingual ASR
- **Authors:** Zheshu Song, Jianheng Zhuo, Yifan Yang, Ziyang Ma, Shixiong Zhang, Xie Chen
- **Year:** 2024 (Interspeech 2024 / arXiv:2406.06619)
- **Link:** https://arxiv.org/abs/2406.06619
- **Main Contribution:** Addresses language interference and catastrophic forgetting when adapting Whisper to new or under-represented languages. Freezes the Whisper backbone and attaches lightweight language-specific LoRA modules to attention layers, enabling modular adaptation without degrading existing languages.
- **Relevance to IndicSpeech:** Directly validates freezing the `whisper-small` backbone and injecting LoRA adapters for target-language ASR rather than overwriting shared multilingual weights.
- **What We Learn:**
  - Freezing the backbone preserves Whisper's acoustic front-end and general priors, which may help out-of-domain generalization (e.g., Kathbath → FLEURS) compared with unconstrained full fine-tuning.
  - Storing only LoRA adapter weights makes multi-experiment checkpointing and deployment in a transcription app lightweight (~7–14 MB per adapter).

#### 2.2 Sparsely Shared LoRA on Whisper for Child Speech Recognition
- **Authors:** Wei Liu, Ying Qin, Zhiyuan Peng, Tan Lee
- **Year:** 2023 (arXiv Sep 2023; ICASSP 2024)
- **Link:** https://arxiv.org/abs/2309.11756
- **Main Contribution:** Systematically benchmarks PEFT methods (standard LoRA, AdaLoRA, and proposed $S^2$-LoRA) on Whisper for low-resource speech adaptation (child speech), analyzing rank allocation and parameter-vs-WER trade-offs against full fine-tuning.
- **Relevance to IndicSpeech:** Establishes empirical methodology for comparing LoRA against full fine-tuning on Whisper under constrained/low-resource data regimes, including rank ablation and out-of-domain evaluation.
- **What We Learn:**
  - Standard LoRA on Whisper's attention projections (`q_proj`, `v_proj`, and extended projection sets) can achieve competitive in-domain adaptation and sometimes better out-of-domain stability than full fine-tuning.
  - Rank sensitivity varies by layer/task, motivating our explicit rank/alpha/LR ablation (**E7**).

---

### 3. Indian-Language & Tamil ASR Benchmarks, Datasets, and Linguistics

#### 3.1 IndicSUPERB: A Speech Processing Universal Performance Benchmark for Indian Languages
- **Authors:** Tahir Javed, Kaushal Santosh Bhogale, Abhigyan Raman, Anoop Kunchukuttan, Pratyush Kumar, Mitesh M. Khapra
- **Year:** 2022 (arXiv Aug 2022; AAAI 2023)
- **Link:** https://arxiv.org/abs/2208.11761
- **Main Contribution:** Introduces the **Kathbath** corpus (1,684 hours of clean human-labeled read speech across 12 Indian languages, collected via the Android crowdsourcing app *Karya*) and defines multi-task speech benchmarks including ASR with explicit **known-speaker (`test_known`)**, **unseen-speaker (`test_unknown`)**, and **naturally noisy (verification-rejected)** evaluation splits.
- **Relevance to IndicSpeech:** Primary source for our training and speaker-generalization/noise evaluation design. For **Tamil**, Kathbath contains **185.1 hours clean** + **95.8 hours noisy**, **158 speakers** (116 male, 42 female), and **171k unique words**.
- **What We Learn:**
  - Table 3 reveals a crucial demographic skew in Tamil `train`: 106 male speakers (80h) vs. only 32 female speakers (92h), and Table 11 shows IndicWav2Vec+LM achieving `7.1%` WER on male vs. `16.7%` WER on female `test_unknown` speakers—making gender-stratified speaker evaluation mandatory in **E6**.
  - `IndicSUPERB` explicitly notes that some speakers in `test_known` also appear in `valid`, so `valid` cannot blindly be treated as speaker-disjoint without checking `speaker_id`.
  - The Kathbath noisy split consists of human-verification-rejected clips, meaning it captures authentic crowdsourced degradation rather than purely Gaussian noise.

#### 3.2 Vistaar: Diverse Benchmarks and Training Sets for Indian Language ASR
- **Authors:** Kaushal Santosh Bhogale, Sai Sundaresan, Abhigyan Raman, Tahir Javed, Mitesh M. Khapra, Pratyush Kumar
- **Year:** 2023 (arXiv May 2023)
- **Link:** https://arxiv.org/abs/2305.15386
- **Main Contribution:** Collates 59 benchmarks across 12 Indian languages (Kathbath, Kathbath-Hard, FLEURS, CommonVoice, IndicTTS, MUCS, GramVaani) and trains **IndicWhisper** by fine-tuning Whisper on >10,700 hours of Indian-language data.
- **Relevance to IndicSpeech:** Provides benchmark context and realistic reference points for fine-tuned Whisper on Tamil across domains (Vistaar reports IndicWhisper Tamil WERs of **24.2%** on Kathbath, **27.5%** on Kathbath-Hard, **25.2%** on FLEURS, and **29.2%** on CommonVoice—noting IndicWhisper uses multi-dataset training and larger compute than our single-dataset `whisper-small` study).
- **What We Learn:**
  - Evaluating on a single benchmark (e.g., Kathbath alone) overestimates real-world generalization; multi-benchmark evaluation (Kathbath clean + noisy + FLEURS) exposes domain shift.

#### 3.3 IndicVoices: Towards Building an Inclusive Multilingual Speech Dataset for Indian Languages
- **Authors:** Tahir Javed, Janki Atul Nawale, Eldho Ittan George, Sakshi Joshi, Kaushal Santosh Bhogale, Deovrat Mehendale, et al. (21 authors, AI4Bharat)
- **Year:** 2024 (arXiv Mar 2024)
- **Link:** https://arxiv.org/abs/2403.01926
- **Main Contribution:** Introduces a large-scale natural/spontaneous Indian speech corpus spanning 22 languages across 145+ districts (74% extempore, 17% conversational, 9% read in v1; later expanded further). In v1 Table 6, Tamil comprises 863 train speakers (100h), 195 test speakers (5h), and 1h validation; the current Hugging Face release scales Tamil further (~423k train examples, 85.2 GB).
- **Relevance to IndicSpeech:** Evaluated as a candidate dataset in `docs/dataset_analysis.md` and provides essential context on the gap between read speech (Kathbath/FLEURS) and spontaneous colloquial speech.
- **What We Learn:**
  - At 85.2 GB download size for Tamil alone, IndicVoices exceeds Kaggle T4 container working storage constraints for full fine-tuning without streaming/sharding infrastructure, and its HF repo lacks a public test split—making Kathbath + FLEURS the right Phase 2–3 choice while reserving IndicVoices (`valid` streaming) for future spontaneous-speech stress testing.

#### 3.4 FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech
- **Authors:** Alexis Conneau, Min Ma, Simran Khanuja, Yu Zhang, Vera Axelrod, Siddharth Dalmia, Jason Riesa, Clara Rivera, Ankur Bapna
- **Year:** 2022 (arXiv May 2022; IEEE SLT)
- **Link:** https://arxiv.org/abs/2205.12446
- **Main Contribution:** Releases an $n$-way parallel speech dataset across 102 languages (~12h/language) built from FLoRes-101 Wikipedia translations, recorded at 16 kHz with explicit speaker-disjoint train/dev/test splits.
- **Relevance to IndicSpeech:** Serves as our independent out-of-domain evaluation dataset (`google/fleurs`, `ta_in` `test` split: 591 utterances, 489 MB) and matches Whisper's original zero-shot multilingual evaluation suite.
- **What We Learn:**
  - FLEURS provides both `transcription` (normalized) and `raw_transcription` (punctuated), enabling us to test normalization sensitivity cleanly.
  - Because `google/fleurs` does not expose a `speaker_id` column in its HF schema, speaker-disjointness relies on the benchmark's published split construction rather than user-verifiable IDs.

#### 3.5 Tamil Diglossia & Dialectal Research (IruMozhi & Literary/Colloquial Dialect ID)
- **Authors:** Kabilan Prasanna, Aryaman Arora (2023); M. Nanmalar, P. Vijayalakshmi, T. Nagarajan (2024)
- **Year:** 2023 / 2024
- **Links:** https://arxiv.org/abs/2311.07804 (*IruMozhi*), https://arxiv.org/abs/2408.13739 (*Literary and Colloquial Tamil Dialect Identification*)
- **Main Contribution:** *IruMozhi* formalizes and benchmarks Tamil diglossia (parallel Literary vs. Spoken Tamil), while Nanmalar et al. (2024) demonstrate acoustic and lexical differences between Literary and Colloquial Tamil in speech recognition contexts.
- **Relevance to IndicSpeech:** Explains why models trained purely on read/literary prompts (Kathbath/FLEURS) can degrade on spontaneous conversational Tamil and warns against naive text normalization that conflates spoken contractions with literary forms.
- **What We Learn:** Diglossia must be tracked as a linguistic error category during qualitative error analysis and documented as a deployment limitation.

---

### 4. Cross-Domain & Robust ASR Evaluation

#### 4.1 Rethinking Evaluation in ASR: Are Our Models Robust Enough?
- **Authors:** Tatiana Likhomanenko, Qiantong Xu, Vineel Pratap, Paden Tomasello, Jacob Kahn, Gilad Avidov, Ronan Collobert, Gabriel Synnaeve
- **Year:** 2021 (Interspeech 2021 / arXiv:2010.11745)
- **Link:** https://arxiv.org/abs/2010.11745
- **Main Contribution:** Shows that single-corpus ASR benchmarks (e.g., LibriSpeech alone) hide severe out-of-domain degradation and demonstrates that training on diverse multi-domain data and evaluating across multiple distinct test sets is necessary to measure true robustness.
- **Relevance to IndicSpeech:** Motivates pairing in-domain Kathbath evaluation with independent out-of-domain FLEURS evaluation and testing whether LoRA preserves cross-domain robustness better than full fine-tuning.
- **What We Learn:** Never claim ASR improvement from a single in-domain test split; always pair in-domain (`test_known`, `test_unknown`) with out-of-domain (`FLEURS ta_in test`) evaluation.

#### 4.2 Robust wav2vec 2.0: Analyzing Domain Shift in Self-Supervised Pre-Training
- **Authors:** Wei-Ning Hsu, Anuroop Sriram, Alexei Baevski, Tatiana Likhomanenko, Qiantong Xu, Vineel Pratap, Jacob Kahn, Ann Lee, Ronan Collobert, Gabriel Synnaeve, Michael Auli
- **Year:** 2021 (Interspeech 2021 / arXiv:2104.01027)
- **Link:** https://arxiv.org/abs/2104.01027
- **Main Contribution:** Quantifies how acoustic domain mismatch between pretraining and target evaluation domains degrades ASR performance and how target-domain exposure mitigates domain shift.
- **Relevance to IndicSpeech:** Frames the trade-off in **RQ2/RQ3/RQ6**: adapting Whisper to Kathbath's mobile microphone acoustics narrows the in-domain acoustic gap, while risking specialization away from cleaner studio/home recordings like FLEURS.
- **What We Learn:** Track both in-domain improvement and out-of-domain retention simultaneously to detect domain overfitting.

---

## Part B: Engineering Tutorials, Documentation & Libraries (Non-Peer-Reviewed)

> **Distinction:** The resources below are official engineering documentation, tutorials, and open-source libraries—not peer-reviewed scientific claims. They govern *implementation correctness*, while Part A governs *scientific methodology and hypotheses*.

#### B.1 Fine-Tune Whisper For Multilingual ASR with 🤗 Transformers
- **Author:** Sanchit Gandhi (Hugging Face)
- **Year:** 2022 (Official Blog / Tutorial)
- **Link:** https://github.com/huggingface/blog/blob/main/fine-tune-whisper.md
- **Main Contribution:** Canonical Hugging Face recipe for sequence-to-sequence Whisper fine-tuning using `WhisperFeatureExtractor`, `WhisperTokenizer`, `WhisperProcessor`, custom `DataCollatorSpeechSeq2SeqWithPadding` (masking pad tokens in labels with `-100`), `forced_decoder_ids = None`, `gradient_checkpointing=True`, `fp16=True`, and `Seq2SeqTrainer`.
- **Relevance to IndicSpeech:** Serves as the starting implementation blueprint for our Full Fine-Tuning baseline (**E3**) and audio preprocessing pipeline.
- **What We Learn:**
  - Crucial bug prevention: set `model.generation_config.forced_decoder_ids = None` and configure `language="tamil"`, `task="transcribe"` cleanly in `WhisperProcessor` / `generate()` kwargs; mask padding in `labels` with `-100` so cross-entropy loss ignores padding.
  - Evaluate with `predict_with_generate=True` and `jiwer` / `evaluate` WER/CER.

#### B.2 PEFT: State-of-the-art Parameter-Efficient Fine-Tuning Methods
- **Authors:** Sourab Mangrulkar, Sylvain Gugger, Lysandre Debut, Younes Belkada, Sayak Paul, Benjamin Bossan, Marian Tietz (Hugging Face)
- **Year:** 2022–present (Open-Source Library)
- **Link:** https://github.com/huggingface/peft
- **Main Contribution:** Provides standardized `LoraConfig`, `TaskType.SEQ_2_SEQ_LM` (or Whisper adapter wrapping), `get_peft_model`, adapter saving/loading (`save_pretrained` / `PeftModel.from_pretrained`), and `merge_and_unload()`.
- **Relevance to IndicSpeech:** Powers all LoRA experiments (**E2, E4, E5, E6, E7**) and lightweight adapter deployment in our final Tamil transcription app.
- **What We Learn:**
  - **Gradient checkpointing + LoRA gotcha:** When using `gradient_checkpointing=True` with frozen base weights in PyTorch, `model.enable_input_require_grads()` (or a forward hook on input embeddings/conv features) is required so backward hooks receive gradients and do not silently drop updates or raise autograd errors.
  - **Whisper feature forwarding:** Ensure `Seq2SeqTrainer` / PEFT wrapper forwards `input_features` (not `input_ids`) cleanly without breaking Whisper's encoder signature.
