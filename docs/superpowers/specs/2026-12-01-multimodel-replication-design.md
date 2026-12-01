# Design: two-model replication of the core compression cells (option B)

**Date:** 2026-12-01 · **Status:** approved by the PI 2026-12-01 · **Branch:** `colab-i1`

## 1. Intent and why
The study so far uses one model (Qwen2.5-1.5B-Instruct). Its main findings are:
- Answer churn under "lossless" compression: sink + window at 50 % changes 88 of 300 answers at 0.0 pt net loss.
- First divergence is a poor damage signal: about 30 % of divergences change the answer even under mild compression.
- INT4 KV damage is early and comes from recent keys (DIAG B).
- NF4 costs more energy than fp32 on a T4.

"Only one model" is the obvious reviewer objection. The PI wants a 4-page workshop paper this cycle (ICLR 2027 workshops, due about late January to early February 2027) that is also good enough to show IISc faculty. This project replicates the core cells on two open models with a different KV design, so the paper can say which findings hold across model families.

The model choice also tests one architectural question the mechanism raises:
- Qwen shares each key/value head across 6 query heads (GQA 6:1).
- SmolLM2 and OLMo-2 share nothing (MHA 1:1).
- OLMo-2 also applies QK-norm, which keeps key values in a tighter range.

If INT4-KV damage spreads through key sharing or through key outliers, the MHA models, and OLMo-2 especially, should lose less. With three models and a family confound this is **descriptive evidence, not a causal test**, and the paper must say so.

## 2. Goals, non-goals, anti-goals
**Goals**
1. For SmolLM2-1.7B-Instruct and OLMo-2-0425-1B-Instruct, produce on GSM8K-300 (the frozen stratified subset):
   - the fp32 reference;
   - the zero-change control (bit-exact);
   - INT8 KV, INT4 KV (per-token, 64-token tail), NF4 weights, and sink + window at 50 %.

   Each cell needs the same metrics as the Qwen cells: accuracy with CI, tertile gaps, KM first divergence, hazard, token ratio, energy (measured or simulated, labelled), and answer-level divergence (`answerdiv`).
2. A cross-model table and one figure: per model, the INT4-KV gap, the NF4 gap, the sink + window churn, and the conversion rate (answer changed | diverged), against the KV-sharing ratio.
3. A frozen prediction page (`research/experiments/X2_replication.md`), committed before launch. Claude drafts its numbers and the PI signs them off before launch (builder check, my call). It uses these yardsticks:
   - **Primary, comparable across models with different baselines:** the *relative* INT4-KV gap (gap ÷ the model's own reference accuracy), and the *excess conversion rate*: P(answer changed | diverged) for INT4 KV minus the same rate for the model's own sink + window cell, which is its mild-compression floor.
   - Absolute gaps, KM first divergence and hazard are reported alongside.
   - **"Churn at no net loss" replicates** if the sink + window net change has a CI covering 0 *and* at least 10 % of answers change.
   - **Disclosed confound:** per-token INT4 uses one scale per head_dim vector. That vector is 64 values for SmolLM2 and 128 for Qwen and OLMo-2, so SmolLM2 gets finer quantisation regardless of key sharing. **OLMo-2 vs Qwen is the clean pair** (same head_dim), and the page says so.

**Non-goals**
- The H1 within-stratum test needs pass@4 difficulty labels, which are skipped. H1 stays a Qwen-only registered result.
- No I5 per-head sweep, no selector, no MATH-500, no 3B, no Llama (gated).
- No re-running or changing any Qwen result.

**Anti-goals (a failure even if everything runs)**
- Pooling energy across models or platforms, or comparing absolute energy across models as if it were one experiment. Within-model ratios are fine.
- Presenting the GQA-vs-MHA contrast as causal.
- Counting a model cell whose control did not pass bit-exact.
- Mixing results folders, so that one model's reference cache is used to score another model's cells.

## 3. Constraints
- **Compute:**
  - Kaggle T4, one GPU, through the q4/q5 private-dataset + script-kernel flow (D-007, memory note `kaggle-kernel-flow`).
  - 12 h per kernel, 30 GPU-h per week, no live logs.
  - The minimum-version budget is already exceeded (19.45 h); this adds about 8 h, which goes in the ledger and in the paper's compute statement.
- **Stack:** the same pinned stack as q4 (torch 2.14.1+cu130, transformers 5.22.1, accelerate 1.15.0, bitsandbytes 0.50.2). transformers 5.22.1 supports `llama` and `olmo2`.
- **Precision:** fp32 for both models (D-001 consistency; T4 has no bf16). fp32 weights: SmolLM2 about 6.8 GB, OLMo-2-1B about 6 GB. MHA makes the KV cache larger:
  - SmolLM2: 24 layers × 32 KV heads × 64 dim, about 0.39 MB per token in fp32, against 0.057 MB for Qwen.
  - So batch size 8 at about 1,350 tokens means about 4.3 GB of KV for SmolLM2. It should fit in 16 GB. The smoke test confirms it, and the fallback is batch size 4.
- **Pre-registration:** these cells are exploratory replications. The prediction page is frozen before launch, and results are labelled exploratory.

## 4. Approaches (picked by the PI 2026-12-01: B)
- **A. Data in hand only:** reframe the paper on the Qwen results. No GPU, but the paper keeps the single-model weakness.
- **B. A + two more model families on the core cells — chosen.** It gives the largest credibility gain per GPU-hour, about 8 h.
- **C. B + a small age-graded KV-precision method:** a positive result, but it carries novelty risk against KIVI-style recent windows and 1–2 weeks of design. Stretch only, if B is finished by early January.

The model pair was also picked by the PI: SmolLM2-1.7B-Instruct and OLMo-2-0425-1B-Instruct, over adding gated Llama-3.2-1B. Both are fully open and need no accounts.

| Model | Layers | Q / KV heads | Sharing | Notes |
|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct (existing) | 28 | 12 / 2 | 6:1 | |
| SmolLM2-1.7B-Instruct | 24 | 32 / 32 | 1:1 | Llama architecture |
| OLMo-2-0425-1B-Instruct | 16 | 16 / 16 | 1:1 | QK-norm |

## 5. Decided parts of the how
1. **One results folder per model.** `RESULTS_ROOT` is set per model (for example `results_smollm2/`, `results_olmo2/`). The cache files are named by task only, so a shared folder would let one model's reference overwrite another's. Qwen keeps `results/`.
2. **The baseline gets switches to skip pass@k difficulty labels and head-statistic recording.**
   - The difficulty step re-samples every problem 4 times, roughly 4× the reference run's time, and the replication doesn't use it.
   - Head statistics aren't needed (there is no I5). Recording them runs the custom attention function and sorts the keys at every step, which inflated Qwen's I1 energy by about 26 % (283 J against the 224 J I8 median).
   - With recording off, the reference run is a clean energy measurement.
3. **The simulated-energy cost model comes from the `latency` micro-benchmark (D-004),** run once per model (about 10 min), not from the baseline fit.
4. **Energy:** the reference and NF4 are measured once each with the NVML counter, on clean runs. Qwen's 3 repeats spread only 0.1 %, so no extra repeats are run. They are labelled "single run" and compared only within a model (NF4 ÷ reference).
5. **One config per model** for the baseline and one for the sweep of the four cells.
   - They take the frozen GSM8K subset, the frozen 8-shot template and max 512 new tokens, plus that model's `name`, `n_layers`, `n_heads` and `dtype: float32`.
   - **System prompt:** none, so the chat template's default applies. That matches Qwen, which ran with `system=None`.
   - Each experiment ID carries the model (for example `R_smollm2`), so nothing collides with the I-series the registered analysis reads.
6. **Order per model on Kaggle:**
   1. pinned setup;
   2. tests;
   3. **gate smoke run:** the reference on the first 30 subset problems at the full 512 tokens. The existing `src.run smoke` decodes only 64 tokens, so its accuracy is meaningless.
   4. baseline: control + reference;
   5. `latency`;
   6. sweep of the four cells with `--skip-existing`.

   One kernel per model, so a failure in one doesn't cost the other. SmolLM2 runs first.
7. **Go/no-go after the gate smoke run.** Stop that model and report back if:
   - its accuracy is below about 25 %; or
   - its fp32 logprobs contain NaNs; or
   - its output runs on: more than 10 % of answers hit the 512-token cap, or it writes new "Question:" blocks after its answer.

   **The harness is not changed per model** (no stop strings, no different answer extraction), because Qwen can't be re-run under such changes. A model that needs them is reported, not patched.
8. **Analysis:** reuse `answerdiv` and the per-cell metrics. Add a small cross-model summary that reads the three results folders and writes the table and figure in goal 2.

## 6. Left to the builder
- The exact config file names and the experiment-ID strings.
- How the cross-model summary is structured (a new `src.run` command or a function in `src/analysis/`), with a unit test on synthetic metrics.
- Whether SmolLM2 needs batch size 4, decided from the smoke test.
- Kernel and dataset names on Kaggle.

## 7. Estimated cost
Per model:
- setup, gate smoke run and control: about 0.6 h;
- reference: about 0.4 h;
- latency: about 0.2 h;
- four cells: about 25 min each.

That's about 2.5–3 h per model, about 6 h for both, and about 8 h with one debugging rerun. That is 2 kernels within one Kaggle week.
