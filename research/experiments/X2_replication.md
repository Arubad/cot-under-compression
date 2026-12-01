# X2 — two-model replication of the core cells (exploratory)

**Status:** 🔒 prediction frozen 2026-12-01 (PI sign-off), before launch · ✅ run 2026-12-01 (r1b SmolLM2, r2 OLMo-2; Kaggle T4)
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

## 4. Result
Runs: r1b (SmolLM2, batch 4, code `91eded9`) and r2 (OLMo-2, batch 8, code `91501a6`), each with its own `RESULTS_ROOT`, pinned stack, gate + control first. Table: `results/archive/analysis_replication/replication_table.csv`; figure `fig_replication.png`. Gaps are in accuracy points, with bootstrap 95 % CIs; a negative gap means the compressed cell scored higher.

| | Qwen2.5-1.5B (6:1, hd 128) | SmolLM2-1.7B (1:1, hd 64) | OLMo-2-1B (1:1, hd 128, QK-norm) |
|---|---|---|---|
| Gate (30 problems) | — | pass, 46.7 % | pass, 66.7 % (cap 6.7 %) |
| Control (0/50 mismatches) | pass | pass | pass |
| Reference accuracy | 64.7 % | 43.3 % | 66.0 % |
| INT8 KV gap | −0.3 [−2.3, 1.7] | −1.0 [−2.7, 0.7] | 0.3 [−0.7, 1.7] |
| **INT4 KV gap** (rel.) | **12.3 [6.3, 17.7] (0.19)** | −1.3 [−6.3, 3.3] (−0.03) | −2.0 [−5.3, 1.3] (−0.03) |
| INT4 KV KM median | 8 | 39 | 62 |
| NF4 gap / KM | 5.7 [0.3, 11.7] / 5 | 5.0 [0.0, 10.0] / 4 | −0.3 [−5.3, 4.3] / 8 |
| NF4 / reference energy (measured) | 1.15 (repeat medians) | 1.16 (341 / 294 J) | 1.51 (304 / 201 J) |
| Sink + window 50 % gap | 0.0 [−4.3, 4.3] | −2.0 [−6.7, 2.7] | **7.0 [2.0, 12.0]** |
| Sink + window answers changed (harmful / helpful) | 88 | 125 (23 / 29) | 117 (41 / 20) |
| Conversion: INT8 / sink + window | 0.30 / 0.32 | 0.53 [0.36, 0.69] / 0.48 [0.42, 0.54] | 0.49 [0.31, 0.66] / 0.41 [0.35, 0.47] |
| Excess conversion (INT4 − sink + window) | 0.17 | 0.09 | −0.10 |
| Simulated energy, INT4 KV (bandwidth model) | 0.90 | n/a (latency OOM) | 0.89 |

Scored against the frozen predictions:

| # | SmolLM2 | OLMo-2 |
|---|---|---|
| P1 gate | ✅ | ✅ |
| P2 reference range | ✅ 43.3 % | ✅ 66.0 % |
| P3 churn at no net loss (sink + window) | ✅ net CI covers 0, 42 % changed | ❌ net loss 7.0 pt (CI excludes 0); 39 % changed |
| P4 conversion 0.2–0.4 | ❌ 0.53 / 0.48 | ❌ 0.49 / 0.41 |
| P5 INT8 lossless | ✅ | ✅ |
| P6 OLMo-2 INT4 rel. gap < 0.19 and excess conversion < 0.17 | — | ✅ −0.03 and −0.10 |
| P7 SmolLM2 INT4 rel. gap < 0.19 | ✅ −0.03 (confounded by head_dim) | — |
| P8 NF4 energy > 1.0 | ✅ 1.16 | ✅ 1.51 |
| P9 NF4 KM ≤ 10 and gap 2–10 pt | ✅ KM 4, 5.0 pt | ❌ KM 8 ✅, gap −0.3 pt ✗ |

SmolLM2 7/8 applicable, OLMo-2 5/8. Neither "counts against" condition fired: OLMo-2's INT4-KV relative gap is −0.03 (needed ≥ 0.19 to count against the mechanism story), and P3 failed in one model, not both.

## 5. Interpretation (exploratory; not a registered hypothesis)
1. **Accuracy hides answer churn in all three models.** Sink + window changes 88–125 of 300 final answers in every model. In two of them the net change is ~0. In OLMo-2 the 7-point net loss is the difference of 41 harmful and 20 helpful flips: 117 answers move for a net of 21. The registered P3 (net CI covers 0) holds in 2/3. The broader claim, that net accuracy understates how many answers compression changes by several-fold, holds in 3/3.
2. **INT4-KV fragility is Qwen-specific among these three.** Both 1:1 models are lossless at INT4 (relative gap −0.03), and OLMo-2 has the same head_dim (128) as Qwen. So the SmolLM2 head_dim confound does not explain the contrast. What remains is that Qwen shares each key across 6 query heads, together with Qwen's known key outliers; OLMo-2's QK-norm also tames key outliers. Three models cannot separate sharing from outliers: this is evidence for "keys that are shared or outlier-heavy are the INT4 risk", not for either alone.
3. **The conversion floor is not a constant.** P4 assumed ~0.3 from Qwen. The 1:1 models convert 0.41–0.53 of divergences under mild compression. The weakest model (SmolLM2) is highest, but OLMo-2 is as accurate as Qwen and still higher, so "weaker model → more fragile answers" does not explain all of it.
4. **Damage rankings flip across models.** Qwen: INT4 KV ≫ NF4 > sink + window ≈ 0. OLMo-2: sink + window (7 pt) ≫ NF4 ≈ INT4 KV ≈ 0. SmolLM2: NF4 (5 pt) > the rest ≈ 0. A selector or recommendation calibrated on one model would pick the wrong method on another. This bears on H3's refutation: no single compression is safe across models.
5. **NF4 never saves energy on the T4.** It costs 1.15–1.51× the fp32 reference energy in all three models (single runs for SmolLM2 and OLMo-2; never pooled across models). All three have 1.5–1.7 B parameters, so model size does not explain why OLMo-2's overhead is largest. Dequantisation-bound kernels on sm75 are a plausible but untested cause.

Caveats: one seed per cell; reference accuracies differ (43–66 %); batch 4 for SmolLM2 against 8 elsewhere; no simulated energy for SmolLM2 (latency OOM, fixed afterwards in `run_bench`); three models are case studies, not a population.

## 6. Next
- Paper: lead with (1) answer churn under flat accuracy, now shown on 3 models; (4) the cross-model rank flip as the practical message; (2) as a mechanism hypothesis with the sharing-vs-outlier confound stated.
- Optional, cheap: a SmolLM2 latency-only rerun (~10 min) plus recomputing its simulated ratios, for a complete energy column.
- Optional, would separate sharing from outliers: a GQA model without QK-norm and without known key outliers, or per-head key-outlier statistics (kurtosis) on the three models we have, CPU-cheap from one forward pass each.
