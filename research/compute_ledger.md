# Compute ledger

Budget: minimum version ~18 T4-hours, full version ~100 (README §5). Wall-clock is measured from launch to results downloaded. Sessions left idle count too.

| Date | Run ID | Platform | GPU | Wall-clock (h) | Cumulative (h) | Notes |
|---|---|---|---|---|---|---|
| 2026-11-09 | SMOKE-01 | Kaggle | T4 ×2 | < 0.1 | 0.1 | fp16 NaNs |
| 2026-11-09 | SMOKE-02 | Kaggle | T4 ×2 | < 0.1 | 0.2 | sparse mask bug |
| 2026-11-21 | SMOKE-03 | Colab | T4 | 0.15 | 0.35 | first Colab session `cot-t4`; control passed, crashed in power summary (`np.trapz`) |
| 2026-11-21 | SMOKE-04 | Colab | T4 | 0.25 | 0.6 | rerun after NumPy-2 fix; exposed D-004/D-005 |
| 2026-11-21 | I1_baseline | Colab | T4 | 1.85 | 2.45 | commit `30249b4`; 08:16–10:03 UTC plus download |
| 2026-11-21 | LAT-01 + Q11 | Colab | T4 | 0.45 | 2.9 | setup at `be82d77`, latency bench (65 s measured), Q11 and Q11b diagnostics |
| 2026-11-21 | SMOKE-05 | Colab | T4 | 0.4 | 3.3 | including the OOM relaunch; session `cot-t4` stopped afterwards |
| 2026-11-21 | (debug) | Colab | CPU | 0.05 | — | `cot-cpu` session, created then stopped; tests ran locally in `.venv` instead |
| 2026-11-21 | q1 day 1 (control, LAT rerun, headstats, I3 ×2 + partial INT2) | Colab | T4 | 1.6 | 4.9 | commit `de32b6c`; session reclaimed ~16:00 UTC by the free-tier cap |
| 2026-11-23 | q2 (attempt 1) | Colab | T4 | 0.4 | 5.3 | commit `2ab4d66`; VM reclaimed ~09:39 UTC during the control gate |
| 2026-11-23 | q2 (attempt 2: control, INT2 crash, NF4) | Colab | T4 | 1.1 | 6.4 | INT2 lost to the OverflowError (0.5 h); NF4 done; queue stopped 10:44 UTC |
| 2026-11-23 | q3 (control, INT2, I4, I6, I8, I5 4/24) | Colab | T4 | 4.7 | 11.1 | commit `16bd6f4`; 10:44–15:25 UTC; reclaimed during I5 cell 5 |
| 2026-11-25 | q4 (attempt 1) | Colab | T4 | 0.4 | 11.5 | commit `086876a`; 04:48–05:12 UTC; reclaimed during the control gate, no cells finished |
| 2026-11-25 | q4 (attempt 2) | Colab | T4 | 0.35 | 11.85 | 05:13–05:34 UTC; reclaimed during the control gate again; halted for the day |
| 2026-11-30 | q4 (attempt 3) | Colab | T4 | ≤0.35 | 12.2 | commit `fa56e56`; 11:43–≤12:05 UTC; reclaimed during the control gate, no cells finished |
| 2026-11-30 | q4 (attempt 4) | Colab | T4 | ≤0.35 | 12.55 | 12:08–≤12:31 UTC; reclaimed during the control gate again; halted for the day |
| 2026-11-30 | q4 (Kaggle: control, I5 20/24) | Kaggle | T4 ×2 (1 used) | 6.9 | 19.45 | commit `1686197`; 16:21–23:12 UTC; control 0.25 h, perhead 6.4 h; minimum version budget (~18 h) now exceeded by ~1.5 h, mostly the reclaimed Colab attempts |
| 2026-12-01 | q5 (Kaggle: control, X1 GSM8K + ARC tail 8) | Kaggle | T4 ×2 (1 used) | 0.8 | 20.25 | commit `62d3c3c`; 02:49–03:36 UTC; control 0.25 h, GSM8K cell 0.33 h, ARC cell 0.08 h |
| 2026-12-01 | r1 attempt 1 (X2 SmolLM2: gate, baseline OOM) | Kaggle | T4 ×2 (1 used) | 0.45 | 20.7 | commit `f8af287`; 04:31–04:57 UTC; gate passed, baseline OOM at batch 8 |
| 2026-12-01 | r1b (X2 SmolLM2: gate, baseline, latency OOM, 4 cells) | Kaggle | T4 ×2 (1 used) | 2.65 | 23.35 | commit `91eded9`; 05:00–07:38 UTC; gate 0.08 h, baseline 0.67 h, latency 0.08 h (OOM), sweep 1.75 h |
| 2026-12-01 | r2 (X2 OLMo-2: gate, baseline, latency, 4 cells) | Kaggle | T4 ×2 (1 used) | 2.4 | 25.75 | commit `91501a6`; 08:15–≤11:03 UTC; queue 2.0 h + setup |
