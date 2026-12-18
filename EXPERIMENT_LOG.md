# IndicSpeech — Experiment Log

> **Integrity Rule:** Only record executed runs and directly observed measurements. Never pre-fill or estimate experimental metrics here.

---

## Logged Runs

| Run ID | Date | Experiment / Stage | Environment | Status | Observed Metrics / Notes |
|---|---|---|---|---|---|
| `P2-AUDIT-LOCAL` | 2026-12-12 | Partial IndicSUPERB tar header inspection | Local Windows CPU | Partial (Network Timeout) | Verified path `kb_data_noisy_m4a/<lang>/<split>/transcription_n2w.txt` and `<utt>-<spk>-<m/f>.m4a` naming from first `425,390` bytes of `noisy/transcripts_n2w.tar`. |
| `P2-SMOKE-KAGGLE` | 2026-12-18 | Stage 1 Kaggle T4 Smoke Test (`notebooks/kaggle_t4_smoke_test.ipynb`) | Kaggle `Tesla T4` (`15.636 GB` VRAM) | **PASSED** | `total_params=243,504,384`; `trainable_params=1,769,472` (`0.7267%`); `peak_vram_gb=1.8732 GB` (BS=4, FP16, grad ckpt); `step_time_sec_bs4=5.7359s` (incl. first-step CUDA warmup); `adapter_mb=6.775 MB`; `reload_logit_max_diff=0.0`; 4-clip sample zero-shot check: `wer_norm=80.0%`, `cer_norm=34.233%`, `wer_raw=81.3333%`, `cer_raw=35.3024%`, `hallucination_rate=0.0%`. |
| `P2-AUDIT-KAGGLE` | 2026-12-18 | Live Official Kathbath + FLEURS Audit (`scripts/audit_datasets.py`, Cell 8) | Kaggle Linux | **PASSED** | Counts: `train=95,769` (`138` spk), `valid=2,770` (`20` spk), `test_known=2,759` (`20` spk), `test_unknown=1,642` (`20` spk), `noisy_test_known=2,480` (`20` spk), `noisy_test_unknown=1,377` (`20` spk), `fleurs_test=591`. Missing speaker IDs: `0` across all splits. `train_vs_test_unknown`: `0` overlap (`is_disjoint=true`); `valid_vs_test_unknown`: `0` overlap (`is_disjoint=true`); `train_vs_noisy_test_unknown`: `0` overlap (`is_disjoint=true`); `train_vs_valid`: `20` overlap; `valid_vs_test_known`: `11` overlap; `train_vs_test_known`: `20` overlap. Kathbath `train` (`95,707` unique normalized sentences) vs. FLEURS `test` (`591` sentences): `0` exact matches (`0.0%`), `0` 5-gram high-overlap matches. Nested manifests generated (`10%=9,580`, `25%=23,947`, `50%=47,890`, `100%=95,769`, all preserving `138` speakers). |
| `E1`–`E7` | Pending | Research Experiments E1–E7 | Kaggle 1× T4 | **Ready for Phase 3** | Phase 2 validation gates satisfied; awaiting Phase 3 execution approval. |
