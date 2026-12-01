# I5 — single-head sparsification over a 6-layer subset

**Status:** 🔒 prediction frozen 2026-11-21 · ✅ minimum version run 2026-11-30 (q3 4/24 on Colab + q4 20/24 on Kaggle) · H2 **under-powered** on the registered rule; floor effect
**Hypothesis served:** H2 · **Theory:** [02 (all)](../theory/02_heavy_attention_H2.md)

## 1. Question
Does a head's accuracy sensitivity to 50 % sparsification track its attention concentration?

## 2. Prediction (frozen 2026-11-21, before launch; draft bullets below are part of it)
**Subset fixed by the rule on I1's head statistics (computed 2026-11-21, before launch): layers [6, 9, 14, 16, 18, 27]**, the lowest-entropy layer (6, H̄ = 1.87) through the highest (27, H̄ = 4.37). Minimum version: heads 0–3 of each layer, so 24 heads, top-k heavy-hitter at 50 %.
- **Pass/fail on Δacc:** |ρ(entropy, Δacc)| < 0.3, so **H2 is predicted to be refuted or under-powered on the registered outcome** (T2.2 noise floor; 21 of 24 heads have |Δacc| ≤ 2 pt).
- **Secondary (A4):** ρ(entropy, mean KL) ≥ 0.4, and |ρ(top-10 % mass, KL)| is larger than |ρ(entropy, KL)|. That would show the premise holds on a continuous outcome, which raw accuracy cannot resolve at n = 300.

- **Layer-selection rule (fixed now, before I1 head statistics exist).** Sort layers by mean per-head entropy from I1 and take the 0, 20, 40, 60, 80 and 100th percentiles, ties broken toward the lower index. *Checked 2026-11-21:* `choose_layer_subset` in `src/interventions/sparsify.py` implements this rule (quantile picks over layers sorted by mean entropy). Its sort was made stable so that ties go to the lower index.
- Most of the 72 heads (6 × 12) show |Δacc| ≤ 1 pt, inside noise (T2.2). A few heads (≤ 10) show multi-point drops. These are expected to be heads with *low* top-k mass and high query dependence (large ε_lev − ε_topk).
- ρ(top-k mass, Δ) is stronger than ρ(entropy, Δ) in magnitude (T2.1).
- On raw Δacc, ρ is attenuated. The KL outcome gives |ρ| larger by ≥ 0.1.
- **Surprise.** A large drop in a low-entropy, high-mass head. That would contradict the bound (theory/02 §1) unless the value contrast is huge, so inspect that head's values before concluding anything.

## 3. Design
`perhead --config configs/perhead_sweep.yaml --minimum`. Est. ~3 GPU-h.

## 4. Result (2026-11-30; q4 on Kaggle T4 at `1686197`; `analyze` locally)
**Run.** Cells 1–4 from q3 (Colab, `16bd6f4`); the cut-off `layer9_head0` and the other 19 from q4 (Kaggle, `1686197`, Colab stack pinned: torch 2.14.1+cu130, transformers 5.22.1, accelerate 1.15.0, bitsandbytes 0.50.2; NumPy 2.1.3 vs Colab 2.4.6). The q4 control gate passed **bit-exact against the Colab-built I1 cache** (0/50 reference mismatches, 0 cache-path and 0 sparse-path mismatches, max |Δlogprob| 0.0), so the Kaggle cells are comparable with the Colab ones. 24/24 cells finished.

**Single-head 50 % top-k is lossless for every head tested.** 20 of 24 heads lose 0 problems; 4 lose exactly one of 300 (0.33 pt): L6H3, L9H0, L9H2 (entropy 1.43–2.10) and L16H2 (3.20). Max mean KL before divergence is 4.9 × 10⁻⁶. No head reaches a finite KM median first-divergence token.

| Statistic | Prediction | Observed |
|---|---|---|
| ρ(entropy, Δacc) — registered | \|ρ\| < 0.3 (refuted or under-powered) | **−0.40** → `test_h2`: **under-powered** (0.3 ≤ \|ρ\| < 0.6) |
| ρ(top-10 % mass, Δacc) — registered | ≤ −0.5 for confirmation | +0.18 |
| ρ(entropy, mean KL) — secondary (A4) | ≥ 0.4 | **0.04** ✗ |
| \|ρ(mass, KL)\| > \|ρ(entropy, KL)\| | yes | 0.09 > 0.04 (both negligible) |
| ρ(entropy, hazard) — secondary | — | 0.09 |
| partial ρ(entropy, Δacc \| ‖W_O‖) | — | −0.43 |
| Heads with multi-point drops | ≤ 10 | **0** |

Figure: `results/archive/analysis_2026-11-30/fig3_perhead_entropy.png`. Full table: `hypothesis_report.json` → `H2.table`.

## 5. Interpretation
- The registered outcome is at its floor: Δacc takes two values (0 and one problem), so ρ = −0.40 is the rank correlation of four single-problem flips with entropy. Its **sign is opposite** to H2's prediction, and the mechanical "under-powered" label (from \|ρ\| alone) should not be read as partial support. See Q17.
- The secondary continuous outcomes, which A4 added to escape this floor, show **no relation** either (\|ρ\| ≤ 0.26 for every head covariate against KL or hazard). So the null is not only a Δacc resolution problem: at 50 % keep, single-head sparsification barely perturbs the model at all (KL ~10⁻⁷–10⁻⁶), whatever the head's entropy.
- This agrees with I4 (all-layer sink+window and top-k at 50 % were already lossless): one head at 50 % is far below the perturbation needed to separate heads.
- No "surprise" head (large drop at low entropy, high mass) occurred.

## 6. Next
- PI decision Q17: how to report H2 (registered verdict vs a floor-effect / refuted-on-secondary framing).
- If H2 is worth a real test, the full-version design needs a stronger perturbation (e.g. 10–25 % keep, or ablating a head's output) so that per-head effects leave the floor; that is a new amendment, not a re-run of this one.

