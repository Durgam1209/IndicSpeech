# IndicSpeech — Project Status

**Current Phase:** Phase 2 (Data Pipeline, Audits & Kaggle T4 Smoke Test) — **COMPLETE & VERIFIED**  
**Last Updated:** 2026-12-18

---

## Phase Progress

| Phase | Scope | Status | Notes |
|---|---|---|---|
| **Phase 1** | Research, dataset inspection, experimental design, T4 budget, risks | **Approved & Preserved** | All 6 docs in `docs/` intact |
| **Phase 2** | Repo scaffolding, normalizer, data/noise/split modules, audit script, tests, Kaggle smoke test & live dataset audit | **Complete & Verified** | `17/17` local `pytest` passed; Kaggle `Tesla T4` smoke test passed (`1.8732 GB` peak VRAM, `0.0` reload diff); live Kathbath/FLEURS speaker & lexical overlap audit passed (`0` overlap on `test_unknown`, `noisy_test_unknown`, and FLEURS `test`) |
| **Phase 3** | Training/evaluation CLIs and execution of E1–E7 on Kaggle T4 | **Code Complete; Ready for Kaggle Execution** | Implemented `evaluator.py`, `error_analysis.py`, `trainer.py`, `run_eval.py`, `run_train.py`, `iter_indicsuperb_audio_split`, and `notebooks/kaggle_phase3_experiments.ipynb`; awaiting Kaggle GPU runs for E1–E7 |
| **Phase 4** | Speech transcription web application | **Not Started** | Depends on Phase 3 checkpoints |

---

## Verified Phase 2 Gate Results
- **Local Unit & Integration Tests (`pytest`):** `17 passed in 31.78s`
- **Kaggle T4 Smoke Test (`P2-SMOKE-KAGGLE`):**
  - GPU: `Tesla T4` (`15.636 GB` total VRAM)
  - Parameters: `243,504,384` total (`1,769,472` trainable = `0.7267%`)
  - Peak VRAM (FP16, `BS=4`, grad ckpt): `1.8732 GB`
  - LoRA Adapter Size: `6.775 MB` | Reload logit max abs diff: `0.0`
- **Live Official Dataset Audit (`P2-AUDIT-KAGGLE`):**
  - `train` (`95,769` utts, `138` speakers) vs. `test_unknown` (`1,642` utts, `20` speakers): **`0` speaker overlap** (`is_disjoint=true`)
  - `train` vs. `noisy_test_unknown` (`1,377` utts, `20` speakers): **`0` speaker overlap** (`is_disjoint=true`)
  - `valid` (`2,770` utts, `20` speakers) shares `20` speakers with `train` and `11` with `test_known`, and `0` with `test_unknown`
  - Kathbath `train` (`95,707` unique sentences) vs. FLEURS `ta_in` `test` (`591` sentences): **`0` exact matches, `0` 5-gram high-overlap matches**
