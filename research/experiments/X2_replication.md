# X2 — two-model replication of the core cells (exploratory)

**Status:** 🔒 prediction frozen 2026-12-01 (PI sign-off), before launch · ⬜ not run
**Design:** `docs/superpowers/specs/2026-12-01-multimodel-replication-design.md` · **Plan:** `docs/superpowers/plans/2026-12-01-multimodel-replication.md`
**Hypothesis served:** none registered. These are exploratory replications of Qwen findings, and the write-up labels them that way.

## 1. Question
Do the Qwen2.5-1.5B findings hold on two open models with a different KV design: SmolLM2-1.7B-Instruct and OLMo-2-0425-1B-Instruct, both MHA with 1:1 KV sharing? Does INT4-KV damage differ between them in the direction that key sharing or key outliers would predict?

## 2. Prediction (frozen 2026-12-01 at PI sign-off, before launch)
Qwen values for reference: reference 64.7 %; INT4-KV relative gap **0.19**; excess conversion (INT4-KV conversion minus sink + window conversion) **0.17**; NF4/reference energy **1.15**; sink + window changes 88/300 answers at 0.0 pt net.

| # | Prediction (each model) | Passes if | Confidence |
|---|---|---|---|
| P1 | The gate passes | accuracy ≥ 25 %, no NaN, ≤ 10 % cap hits and run-ons | medium (chat templates untested) |
| P2 | Reference accuracy: SmolLM2 35–55 %, OLMo-2 45–70 % | inside the range | low |
| P3 | **Churn at no net loss replicates** for sink + window 50 % | net-change CI covers 0 **and** ≥ 10 % of answers change | medium–high |
| P4 | Conversion floor | conversion rate for INT8 KV and sink + window in 0.2–0.4 | medium |
| P5 | INT8 KV is lossless | \|gap\| ≤ 2 pt | high |
| P6 | **Sharing / outlier contrast, clean pair:** OLMo-2's INT4-KV relative gap is below Qwen's | OLMo-2 rel. gap < 0.19 (expected ≤ 0.12), and excess conversion < 0.17 | medium |
| P7 | SmolLM2's INT4-KV relative gap is also below Qwen's | < 0.19. **Confounded:** head_dim is 64 against 128, so per-token INT4 is finer for SmolLM2 regardless of sharing | medium |
| P8 | NF4 costs more energy than fp32 | measured NF4/reference energy > 1.0 (single run each, NVML counter) | high (bitsandbytes NF4 is dequant-bound on sm75) |
| P9 | NF4 diverges early with a moderate loss | KM median first divergence ≤ 10 tokens; gap 2–10 pt | medium |

**What would count against the mechanism story:** OLMo-2's INT4-KV relative gap ≥ 0.19. That is, with no key sharing, QK-norm and the same head_dim, it would be at least as fragile as Qwen. **What would count against the headline:** P3 failing in both models, meaning answer churn is a Qwen quirk.

## 3. Design
Per model, on its own `RESULTS_ROOT` and Kaggle T4, with the pinned stack:
1. `gate --n 30` (512 tokens);
2. `baseline --no-difficulty --no-head-stats` (control + clean reference);
3. `latency`;
4. `sweep` of the `R1_core` cells: INT8 KV, INT4 KV (per-token, 64-token tail), NF4 (fp32 compute), sink + window 50 %.

Analysis: `answerdiv` per root, then `replication` across the three roots. SmolLM2 runs first, and OLMo-2 only after SmolLM2 passes verification. Estimated 6–8 GPU-h in total.

## 4–6. Result / Interpretation / Next
_(after run)_
