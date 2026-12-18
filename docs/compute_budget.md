# IndicSpeech — Kaggle NVIDIA T4 Compute Feasibility & Budget

---

## 1. Hardware & Platform Constraints (Conservative Baseline)

| Resource | Kaggle 1× NVIDIA T4 Spec | Operational Assumption / Hard Limit |
|---|---|---|
| **GPU Architecture** | NVIDIA Tesla T4 (Turing, SM 7.5) | **FP16 Tensor Cores supported; NO native BF16 hardware** (`fp16=True` mandatory) |
| **GPU VRAM** | 16 GB GDDR6 (~15.0 GiB usable after CUDA context) | Target peak VRAM **≤ 12.5 GB** to leave headroom against fragmentation/eval spikes |
| **Peak FP16 Compute** | ~65 TFLOPS (mixed-precision dense) | Conservative effective utilization **~25–35% MFU** due to autoregressive/data overhead |
| **System RAM** | ~13–29 GB (VM dependent) | Keep DataLoader `num_workers ≤ 2`, avoid materializing full decoded waveforms in RAM |
| **Working Disk (`/kaggle/working`)** | **~19.5 GB** persistent output cap | **Never** cache raw 21.4 GB Kathbath HF dataset in `/kaggle/working` |
| **Scratch Disk (`/tmp` / `/kaggle/temp`)** | Ephemeral session storage (~50–70 GB typical) | Cache downloaded HF shards or pre-sliced datasets in `/tmp`; wiped on session end |
| **Session & Weekly Quota** | ~9–12h max continuous run; **~30h/week GPU** | Design runs as ≤ 3–4h resumable chunks with checkpointing |

---

## 2. Exact Memory Breakdown: `openai/whisper-small` (`241.73M` Params)

Using verified parameter counts (`241,734,912` total; `240,582,912` trainable in full FT; `1,769,472` trainable for LoRA `r=16` on `q_proj, v_proj`):

### 2.1 Inference / Zero-Shot Evaluation (E1, E5, E6)
- Model weights in FP16: $241.73\text{M} \times 2\text{ B} \approx 483\text{ MB}$
- CUDA context + cuDNN workspace: $\approx 600\text{ MB}$
- Encoder + KV-cache activations at `eval_batch_size = 16`: $\approx 0.6\text{–}1.2\text{ GB}$
- **Total Peak Inference VRAM:** **~1.7–2.3 GB** (very fast and completely safe on T4).

### 2.2 Full-Model Fine-Tuning (E3) — Mixed Precision (`fp16=True`, AdamW)
PyTorch AMP maintains FP32 master weights, FP16 forward weights, FP32 gradients, and FP32 AdamW first/second moments ($m, v$):
$$\text{Static VRAM} = \underbrace{483\text{ MB}}_{\text{FP16 weights}} + \underbrace{962\text{ MB}}_{\text{FP32 master}} + \underbrace{962\text{ MB}}_{\text{FP32 grads}} + \underbrace{1925\text{ MB}}_{\text{AdamW } m,v} \approx \mathbf{4.33\text{ GB}}$$
Add CUDA context ($\sim 0.6\text{ GB}$) $\rightarrow$ **~4.9–5.2 GB before any batch activations!**

Now add activation + logit memory for batch size $B$ and Tamil target sequence length $L_{\text{tgt}} \le 256$ (up to 448):
- Decoder output logits cast to FP32 for `CrossEntropyLoss`: $B \times L_{\text{tgt}} \times 51865 \times 4\text{ B}$. At $B=8, L_{\text{tgt}}=200$: $\approx 332\text{ MB}$ (at $B=16, L_{\text{tgt}}=448$: $\approx 1.49\text{ GB}$!).
- 24 Transformer layers activations:
  - *Without gradient checkpointing* at $B=16$: ~5–7 GB $\rightarrow$ **11–14+ GB (high OOM risk on long utterances / eval transitions)**.
  - ***With `gradient_checkpointing=True`* and `per_device_train_batch_size=8`, `gradient_accumulation_steps=4` (effective $B=32$):** Activation memory drops to **~2.0–3.0 GB** $\rightarrow$ **Peak VRAM ~8.0–9.5 GB (safe on 16 GB T4!)**.

### 2.3 LoRA Fine-Tuning (E2, `r=16` on `q_proj, v_proj`, `1.77M` Trainable Params)
Frozen backbone sits in FP16 only (**no** FP32 master copy, **no** gradients, **no** AdamW state for 99.27% of weights):
$$\text{Static VRAM} = \underbrace{483\text{ MB}}_{\text{Frozen FP16 base}} + \underbrace{28\text{ MB}}_{\text{LoRA FP32+grads+AdamW}} \approx \mathbf{0.51\text{ GB}}$$
Add CUDA context ($\sim 0.6\text{ GB}$) + activations:
- **With `gradient_checkpointing=True` (using `model.enable_input_require_grads()`) at $B=16, \text{grad\_accum}=2$ (effective $B=32$):** **Peak VRAM ~4.5–6.0 GB**.
- **Without gradient checkpointing at $B=8, \text{grad\_accum}=4$:** **Peak VRAM ~5.5–7.5 GB** (faster step time while still safely inside 16 GB!).
- **VRAM Savings:** LoRA reduces static state by **~3.82 GB** and peak training VRAM by **~3–4 GB** compared with Full FT.

---

## 3. Training Duration & Compute Estimates (Labeled Assumptions)

**Explicit Assumptions:**
1. Kathbath Tamil `train` = **95,762 utterances** (~172 hours; average utterance $\approx 6.5\text{s}$).
2. At effective batch size `32`, 1 epoch = $\lceil 95{,}762 / 32 \rceil = \mathbf{2{,}993\text{ steps}}$.
3. **Data I/O assumption:** Audio decoding + resampling + log-Mel extraction happens **either** via pre-extracted/cached Arrow shards in `/tmp` or multi-worker CPU prefetch (`num_workers=2`), avoiding single-threaded `.m4a` decoding inside the GPU loop. (If decoded synchronously on 2 Kaggle CPUs, CPU bottleneck can double wall time—hence Stage 1 smoke test measures actual throughput!).
4. Conservative T4 step-time assumptions at effective batch size `32` (`eval` with `predict_with_generate=True` done on a 500-utterance validation slice during training, full validation at end):
   - **LoRA** (without grad checkpointing, $B=8\times4$, or with grad ckpt $B=16\times2$): conservatively **~0.8–1.3 sec/step** $\rightarrow$ **~40–65 min per epoch** ($\approx 2.0\text{–}3.2\text{ hours}$ for 3 epochs on 100% data).
   - **Full FT** (`gradient_checkpointing=True`, $B=8\times4$): conservatively **~1.2–1.8 sec/step** $\rightarrow$ **~60–90 min per epoch** ($\approx 3.0\text{–}4.5\text{ hours}$ for 3 epochs on 100% data).
   - **Validation (`predict_with_generate=True`):** Autoregressive decoding on 2,770 clips takes ~10–20 min per full pass; evaluate on a fixed **500-utterance speaker-stratified dev slice** per epoch (~2–3 min) and run full evaluation post-training.

### Budget Summary Across Experiments (Conservative Estimates)

| Experiment(s) | Runs | Data Size | Est. T4 GPU Hours | Fits 30h/wk Kaggle Quota? |
|---|---|---|---|---|
| **Stage 1: Smoke Test** | 1 | 500 clips (50 steps) | ~0.2h (10 min) | Yes |
| **E1: Zero-Shot Baseline** | 1 eval | All eval splits | ~0.4h (25 min) | Yes |
| **E7: LoRA Ablation (OFAT)** | ~10 short runs | 25% (`~24k` clips, 2 epochs = 1,500 steps each) | ~0.4h × 10 = **~4.0h** | Yes (split across 2 sessions) |
| **E2: LoRA 100% + E4 (10,25,50%)** | 4 runs | 10%–100%, 3 epochs | `0.3 + 0.7 + 1.4 + 2.8` = **~5.2h** | Yes |
| **E3: Full FT 100% + E4 (10,50%)** | 3 runs | 10%, 50%, 100%, 3 epochs | `0.4 + 2.0 + 4.0` = **~6.4h** | Yes |
| **E5 & E6: Noise + Speaker Evals** | 3 models × sweeps | Eval splits only | ~1.5h | Yes |
| **Total Estimated Research Budget** | — | — | **~17.7 hours** (with ~12h buffer inside 1 week, or split cleanly across 2 weeks) | **Feasible** |

---

## 4. Storage & Checkpoint Management Strategy

1. **Dataset Cache Policy:**
   - Set `HF_HOME=/tmp/hf_cache` and `HF_DATASETS_CACHE=/tmp/hf_datasets` in Kaggle so the **21.41 GB** Kathbath Tamil download never fills `/kaggle/working` (`19.5 GB` limit).
   - For E4 (`10%, 25%, 50%`) and E7 (`25%`), materialize a lightweight manifest of selected utterance IDs/indices (or save only the 25% precomputed shard) rather than duplicating audio copies on disk.
2. **Checkpoint Footprint:**
   - **LoRA adapter (`r=16`, `q_proj, v_proj`):** `1.77M × 2 bytes (FP16) ≈ 3.5 MB` (or `~7 MB` in FP32 safetensors). Keeping all 10+ LoRA experiment adapters uses **< 150 MB total**!
   - **Full Fine-Tuning checkpoint:** Model weights (`~483 MB` FP16 / `~967 MB` FP32) + AdamW optimizer states (`~1.9 GB`) = **~2.9 GB per saved step**!
   - *Rule:* For Full FT, always configure `save_total_limit=1`, `save_only_model=False` only while actively resuming across a session boundary, and immediately strip `optimizer.pt` / export FP16 weights (`~483 MB`) once training finishes.

---

## 5. Four-Stage Execution Strategy

1. **Stage 1 — End-to-End Smoke Test (~10–15 min):**
   - Load `google/fleurs` `ta_in` (`validation`/`test`, 489 MB) + 500 Kathbath `train` samples.
   - Verify tensor shapes, `-100` label masking, `enable_input_require_grads()`, Tamil NFC normalization, WER/CER computation, and measure **exact ms/step and peak VRAM** on Kaggle T4 before committing to full runs.
2. **Stage 2 — Baseline & Initial LoRA (E1 + E2-25%/E7 subset, ~4–5h):**
   - Run E1 zero-shot evaluation across all test splits.
   - Run E7 LoRA ablation on the 25% subset to lock optimal `(r, alpha, dropout, lr)` without wasting full-epoch GPU quota.
3. **Stage 3 — Expanded LoRA Scaling & Robustness (E2-100%, E4-LoRA, E5, E6, ~6h):**
   - Train LoRA across `10%, 25%, 50%, 100%` and run full noise (E5) and speaker/gender (E6) evaluations.
4. **Stage 4 — Full Fine-Tuning & Head-to-Head Comparison (E3 + E4-FullFT, ~6–7h):**
   - Train Full FT (`gradient_checkpointing=True`, `save_total_limit=1`) at `10%, 50%, 100%` (resuming safely via checkpoint if a session approaches 6h), run identical E5/E6/FLEURS evaluations, and compute paired bootstrap significance tests against LoRA.
