# Experiment log — cot-under-compression

Every configuration run gets an entry **before** launch (fill `Expected`) and is completed **after** it finishes (fill `Observed`, `Next change`). Append-only. The W&B project `cheap-tokens` mirrors entries, keyed by `config_hash`. Energy repeats are logged as separate lines under `Observed`. Progress at the milestone level is tracked in [`ROADMAP.md`](ROADMAP.md).

Config hash = first 12 hex characters of `sha256` over the resolved YAML (`python -m src.utils.config_hash configs/<file>.yaml`).

## Entry format

```
## YYYY-MM-DD — <experiment id> — <one-line title>
- Config: configs/<file>.yaml  (hash: <12 hex>)
- Git commit: <short sha>
- Model / task / n_problems:
- Hardware: <GPU, platform, driver>
- Wall-clock / GPU-h:
- Expected: <pre-registered prediction for this cell, with numbers>
- Observed: <accuracy ± CI overall and by tertile; median first-divergence; tokens/s; peak mem; energy J/problem (3 repeats); link to results/<run>/table.csv>
- Control status: <did the zero-change control reproduce FP16 bit-exactly on this commit?>
- Next change: <exactly one thing changed before the next run, and why>
```

---

## 2026-10-13 — TEMPLATE — I3 KV INT4 per-token, Qwen2.5-1.5B, GSM8K-300 (example entry, not a real run)

> **This entry is a template.** Placeholder values illustrate the required fields; nothing below was run.

- Config: configs/kv_quant_sweep_1p5b.yaml  (hash: `0000deadbeef`)
- Git commit: `abc1234`
- Model / task / n_problems: Qwen2.5-1.5B-Instruct / GSM8K stratified subset / 300
- Hardware: 1× T4 16 GB, Kaggle, driver _
- Wall-clock / GPU-h: 0.35 h
- Expected: overall accuracy a few points below FP16; long-tertile gap ≥ 2× short-tertile gap (H1); median first-divergence token lower than the INT8 run.
- Observed: _(to be filled) acc X ± CI (short Y, mid Z, long W); T_div median _; tokens/s _; peak mem _ GB; energy _ / _ / _ J per problem; results/I3_kv_int4_tok/table.csv_
- Control status: zero-change control on commit `abc1234`: 300/300 token sequences identical to FP16 cache, max |Δlogit| = _ — PASS/FAIL.
- Next change: _(to be filled) e.g. "none — proceed to INT4 per-channel" or "switch NVML polling 1 Hz → 10 Hz because energy repeats disagreed by > 15 %"._

---

_(real entries start below)_

## 2026-11-09 — SMOKE-01 — first smoke test on Kaggle T4: fp16 produces NaN logprobs

- Config: src/smoke.py defaults (dtype auto → fp16 on T4)
- Git commit: `db2dc4f`
- Model / task / n_problems: Qwen2.5-1.5B-Instruct / GSM8K / 12 control problems
- Hardware: Kaggle T4 x2, Internet On
- Wall-clock / GPU-h: < 0.1 h (download + 3 control passes)
- Expected: zero-change control bit-exact, fp16 accuracy in the 55–75 % range.
- Observed: `nan_in_logprobs: true`, `accuracy_fp16: 0.0`, control `passed: false`. Cache-path and sparse-path mismatches were both 0, so the three code paths agree with each other; the NaNs come from the fp16 forward pass itself (known Qwen2.5 fp16 overflow; T4 has no bf16).
- Control status: FAIL on `db2dc4f` (harness-level, not a sweep).
- Next change: switch `model.dtype` to `float32` in every config and in the smoke defaults. Decision for the pre-registered "fp16 vs fp32" question: **fp32 is the reference precision for all 1.5B experiments.** Consequence: measured latency/energy baselines are fp32, so the weight-quantisation arm (I2) compares INT8/NF4 against an fp32 rather than fp16 reference. Re-run the smoke test on the new commit.

## 2026-11-09 — SMOKE-02 — second smoke test (fp32): sparse attention path not bit-exact

- Config: src/smoke.py defaults (fp32)
- Git commit: `16d79df`
- Model / task / n_problems: Qwen2.5-1.5B-Instruct / GSM8K / 12 control problems
- Hardware: Kaggle T4 x2
- Observed: `nan_in_logprobs: false` (fp32 fix worked), `cache_path_mismatches: 0`, but `sparse_path_mismatches: 12/12`, `max_abs_logprob_diff_sparse_vs_eager: 14.03`. `accuracy_fp16: 0.17` on 12 problems with 64-token answers (not meaningful; smoke truncates CoT).
- Diagnosis: transformers' mask builder selects a mask function by `config._attn_implementation`. Our custom "sparse" implementation was registered with `AttentionInterface` but not `AttentionMaskInterface`, so it did not receive the eager float additive mask. Reproduced on CPU with a 2-layer random Qwen2 and left padding: the padded sequence diverges (new `tests/test_sparse_control_cpu.py`, fails on `16d79df`, passes after the fix).
- Control status: FAIL on `16d79df` (harness-level).
- Next change: register `eager_mask` for "sparse" in `AttentionMaskInterface`; `sparse_attention_forward` also normalises None / bool masks to float additive and prints the mask kind it receives once. Smoke prints torch/transformers versions. Re-run smoke.

## 2026-11-21 — SMOKE-03 — first Colab smoke test: zero-change control passes; NumPy-2 crash

- Config: src/smoke.py defaults (fp32)
- Git commit: `939eb32` (shipped as `git archive`)
- Model / task / n_problems: Qwen2.5-1.5B-Instruct / GSM8K / 30 (12 control)
- Hardware: Colab Tesla T4 15 GB, driver 580.82.07; Python 3.13.16, torch 2.14.1+cu130, transformers 5.22.1, NumPy 2
- Expected: control bit-exact on all three paths after the SMOKE-02 mask fix.
- Observed: `cache_path_mismatches: 0`, `sparse_path_mismatches: 0`, `max_abs_logprob_diff_sparse_vs_eager: 0.0`, no NaN. The sparse function receives a float mask (8, 1, 830, 830). Crashed in `PowerMeter.energy_j`: `np.trapz` removed in NumPy 2. NVML on the Colab T4 reports power (67 W against a 70 W cap) and a cumulative energy counter.
- Control status: **PASS** on `939eb32`.
- Next change: `np.trapezoid` fallback; re-run.

## 2026-11-21 — SMOKE-04 — smoke re-run: all cells run; diagnostics expose three harness bugs and a broken cost model

- Config: src/smoke.py defaults (fp32); git commit `939eb32` + NumPy-2 fix (uncommitted, shipped by hand)
- Hardware / stack: as SMOKE-03
- Expected: every cell runs or fails attributably.
- Observed: every generation cell ran; the final `analyze` crashed on `None` keys in `pareto.aggressiveness`. Per-cell diagnostics are in research/experiments/SMOKE.md. Single-head (L3 H0) and all-head top-k sparsification diverged at token 0 with acc 0 (pad-row NaN). `quanto`/`hqq` were identical to fake (the backend key was dropped by `resolve`). In-run latency fit: BW 0.27 GB/s, intercept −23 s, giving negative simulated energies. KV INT4 per-token T_div 1, per-channel T_div 17.5. LLM.int8 casts activations to fp16.
- Control status: PASS (as SMOKE-03).
- Next change: fixes and decisions D-004 / D-005 in research/decisions.md, with regression tests (22 tests pass). SMOKE-05 re-run at the fix commit after I1. Open PI questions Q9–Q11.

## 2026-11-21 — I1 — fp32 reference on the frozen GSM8K-300 subset

- Config: configs/baseline.yaml; git commit `30249b4`; subset frozen in the same commit (tertile boundaries 94 / 140)
- Hardware: Colab T4 (`cot-t4`), as SMOKE-03
- Expected: see research/experiments/I1_baseline.md §2 (accuracy 62–74 %, < 3 % truncated, strata easy 40–60 / medium 25–40 / hard 8–20 %, control bit-exact on 50).
- Observed: accuracy **64.7 %** [59.3, 70.0] on 300; 3/300 truncated; mean 137 generated tokens; strata easy 100 / medium 145 / hard 55 (greedy acc 95 / 63 / 15 %); tertile acc 84 / 63 / 47 %; control 0/50 mismatches on both paths, max |Δlogprob| 0.0; 67.0 W, **283 J/problem**, ≈130 ms/step at B = 8; top-10 % mass > 0.9 for 97 % of heads in layers 8–20, highest-entropy layers 27 and 1; in-run latency fit r² 0.04 (not identifiable, as D-004 expected). Config hash `90fe3aeb6018`; finished 10:03 UTC. Artefacts in `results/archive/I1_baseline/`.
- Control status: **PASS** (50/50).
- Next change: none needed for I1. Before I5, add a sink-share accumulator to the head recorder (Q12).

## 2026-11-21 — LAT-01 and Q11 — decode cost model and KV per-token collapse diagnostics

- Commit `be82d77` (LAT-01: `python -m src.run latency --config configs/baseline.yaml`) and `bea36fb` (tools/colab/q11_kv_recon.py and q11b_tail_ablation.py, 8 subset problems)
- Hardware: Colab T4 `cot-t4`
- Expected: KV < 10 % of step time (T3.1). Per-token INT4 collapse explained by key-outlier channels (Q11).
- Observed: step = 35.1 ms + 0.64 ms·B + 4.69 µs·B·t (r² 0.996), so KV is 46 % of step time at B = 8, t = 900 (T3.1 refuted for time). The INT4 per-token collapse is real and comes from keys only. A 64-token fp tail cuts first-step KL from 9.8 to 0.09. Details in research/experiments/DIAG_latency_kv.md.
- Next change: PI decisions Q13 (I3 tail) and Q14 (KV cost reference).

## 2026-11-21 — SMOKE-05 — smoke re-run at the fix commit

- Config: src/smoke.py defaults (fp32); git commit `be82d77`
- Hardware: Colab T4 `cot-t4`, as SMOKE-03
- Expected: single-head T_div well above 0, top-k close to the reference, quanto/hqq genuinely exercised.
- Observed: top-k 50 % acc 0.167 / T_div 62.5; single head acc 0.167 / T_div 37.5; KV per-token 0.0 / 1, per-channel 0.267 / 17.5; INT8 weights 0.10 / 9. `hf_quanto` and `hf_hqq` raise ImportError (packages not installed on Colab). First attempt OOM'd on GPU memory held by the Colab kernel after the in-kernel Q11 scripts; relaunched after tools/colab/free_gpu.py. Full run completed with "SMOKE OK".
- Control status: **PASS**.
- Next change: none for the harness. Installing `optimum-quanto` / `hqq` is optional (they are only a cross-check backend).

## 2026-11-21 — q1 queue (day 1) — control, LAT-01 rerun, head stats, I3 INT8/INT4 per-token + tail
- Git commit: `de32b6c` (amendments A1–A9); Colab T4 session `cot-t4`, same stack as I1 (torch 2.14.1+cu130, transformers 5.22.1, NumPy 2.4.6); 34/34 unit tests pass on the VM
- **Control** (50 problems): cache / sparse paths 0 mismatches, max |Δlogprob| 0.0, and **0/50 mismatches against the cached I1 reference** (new check). PASS. Cross-session determinism holds, so cells from different VMs and days can be combined.
- **LAT-01 rerun:** α 36.3 ms, γ 0.42 ms, β 4.79 µs per token per sequence, r² 0.995 (first run: 35.1 / 0.64 / 4.69). 65.8 W.
- **headstats** (100 problems): sink share, top-1 % mass and ‖W_O‖ merged into `head_stats.csv`. I1 columns unchanged.
- **I3 INT8 per-token + 64 tail** (hash `d8a8fbada0c4`): Expected (frozen): ≥ 60 % censored, KM median ∞, |gap| ≤ 1.5 pt. Observed: acc 65.0 % [59.7, 70.3], gap −0.3 pt, token count 1.00× the reference, **76 % censored, KM median ∞** (CI lower bound 216), hazard 2.15e-3 per token. 19.0 min, 36.1 tok/s, 7.9 GB peak. Measured 249.9 J/problem (counter; polled 250.3). Simulated energy: primary 277 J (ratio 0.978), eager 191 J (0.672), both × the I1 reference of 283 J until I8. ✅ as predicted.
- **I3 INT4 per-token + 64 tail** (hash `9a1044994f1f`): Expected: KM median 15–120, gap 2–10 pt, token count 1.00–1.10×. Observed: acc 52.3 % [47.0, 58.7], **gap 12.3 pt**, **KM median 8 tokens [7, 11]**, 2 % censored, hazard 6.75e-2, **token count 0.93×**. Tertile gaps 11 / 13 / 13 pt (flat). 18.8 min. Primary 256 J (0.904), eager 162 J (0.573). ❌ worse and earlier than predicted, with shorter chains.
- Hazard ratio INT4/INT8 ≈ 31 → β ≈ 1.2 (theory: β ≈ 1; two points only).
- Note: the counter-measured energy of the two fake-quant cells (≈ 248–250 J) is ~12 % below I1's polled reference (283 J, another session). The I8 repeats re-measure the reference with the counter. Until then the simulated energies above are provisional.
- **Session reclaimed at ~16:00 UTC (free-tier cap)** during INT2 (≈ 25 % done; partial cell lost, reruns). Saved: `results/archive/q1_live.tgz` (15:49 UTC). Remaining queue resumes the next day.
- Next change: none. Resume the same queue with `--skip-existing` (the first three commands are already done and are dropped from the resumed queue).

## 2026-11-23 — q2 queue (resume of q1) — control gate, I3 INT2, I2 NF4, I4 sparse, I6 ARC, I8/I7 frontier, I5 per-head
- Git commit: `2ab4d66` (no `src/`, `configs/` or `tests/` change since `de32b6c`, so config hashes match q1); new Colab T4 session `cot-t4`; 34/34 unit tests pass on the VM. Day-1 results restored from `results/archive/q1_live.tgz`.
- Queue (in order, `tools/colab/queue.py`, QUEUE_ID `q2`; the first command is the gate):
  1. `control --config configs/baseline.yaml`
  2. `sweep --config configs/kv_sweep.yaml --minimum --skip-existing` (INT8 / INT4 done in q1 → INT2 per-token only)
  3. `sweep --config configs/weights_sweep.yaml --minimum --skip-existing` (NF4, fp32 compute)
  4. `sweep --config configs/sparse_sweep.yaml --minimum --skip-existing` (sink+window, top-k at 50 %)
  5. `sweep --config configs/controls_math_arc.yaml --minimum --skip-existing` (ARC reference, KV INT4, NF4 on 200 problems)
  6. `frontier --config configs/frontier.yaml --skip-existing` (I8: 3 repeats of reference and NF4; I7 selector table)
  7. `perhead --config configs/perhead_sweep.yaml --minimum --skip-existing` (I5, last because it is the longest)
- Expected: as frozen on each experiment page (I2, I3, I4, I5, I6/I8, I7 — all 🔒 2026-11-21). Control: 0/50 mismatches on both paths and against the I1 cache.
- Observed:
  - Attempt 1 (session allocated ~09:15 UTC): **VM reclaimed at ~09:39 UTC** during the control gate. Nothing lost. One reallocation succeeded at once.
  - Attempt 2: **control PASS** (0/50 on cache and sparse paths, max |Δlogprob| 0.0, **0/50 against the I1 cache**). Cross-session determinism holds again.
  - **KV INT2 per-token crashed** after 1774 s of decoding (`OverflowError: cannot convert float infinity to integer` in `normalise_number`). Degenerate INT2 text contains a digit run too long for a float. The cell was lost; nothing was written. Fixed in `16bd6f4` (non-finite values stay as text; regression test `tests/test_answer_overflow.py`). The queue moved on (only the first command is a gate).
  - NF4 (I2) ran to completion at `2ab4d66`. The fix cannot change its result: only an overflowing number reaches the new branch, and that crashed before. The queue was then stopped and relaunched as `q3` at `16bd6f4` (same command list, control as the gate again, since the harness changed).

## 2026-11-23 — q3 queue — control gate, I3 INT2, I4 sparse, I6 ARC, I8 repeats + I7 selector table, I5 per-head (partial)
- Git commit: `16bd6f4` (OverflowError fix); same Colab T4 session `cot-t4` as q2 attempt 2; 36/36 unit tests pass on the VM. q2 results (incl. NF4) restored from `/content/q2_results.tgz`. Queue: the same 7 commands as q2, QUEUE_ID `q3`.
- Expected: as frozen on each experiment page.
- Observed:
  - **Control PASS** at `16bd6f4` (0/50 cache and sparse paths, max |Δlogprob| 0.0, 0/50 against the I1 cache).
  - **I3 KV INT2 per-token** (`4bd25fe3f765`): acc 9.7 % [6.3, 13.0], gap 55.0 pt, KM median 3 [2, 3], 1.51× tokens (89/300 at the 512 cap), 415 J/problem measured. → `research/experiments/I3_kv.md`.
  - **I4** sink + window 50 %: 64.7 %, gap 0.0, KM 15. Top-k 50 %: 65.3 %, gap −0.7, KM 240. Simulated, primary cost ratio 0.972 / 0.974. → `I4_sparse.md`.
  - **I6 ARC** (200): reference 76.5 %, KV INT4 78.0 % (gap −1.5), NF4 71.0 % (gap 5.5). → `I6_I8_controls_energy.md`.
  - **I8 repeats** (counter): reference 224.5 / 224.3 / 224.4 J, NF4 257.7 / 258.0 / 258.0 J. Spread 0.1 %. The reference energy for every ratio becomes 224.4 J (I1's polled 283 J was 26 % high).
  - **I5 per-head**: 4 of 24 cells done (layer 6, heads 0–3): gaps 0.0 / 0.0 / 0.0 / +0.3 pt, 95–100 % censored. The 5th cell (first head of the next layer) was in progress when the VM was reclaimed and is lost.
  - **VM reclaimed at ~15:25 UTC** (free-tier cap), after ~5.7 h of this session. Halted per the free-tier rule. Saved: `results/archive/q3_live.tgz` (15:14 UTC).
- **Analysis** (local, `python -m src.run analyze` at `ef98c6d`, which fixes the string tertile-key bug that had silently skipped H1's length clause): **H1 refuted**, **H3 refuted (preliminary, minimum scale)**, H2 pending I5. Outputs in `results/archive/analysis_2026-11-23/` (hypothesis_report.json, frontier tables, figs 1, 2, 4).
- Control status: PASS at `16bd6f4`.
- Next change: resume I5 tomorrow at `ef98c6d` (analysis-only change; run path and config hashes unchanged). New session → `ship.sh` → `setup_vm.py` → upload `results/archive/q3_live.tgz` → `restore_results.py` (ARCHIVE=/content/q3_live.tgz) → queue `q4`: `control --config configs/baseline.yaml;;perhead --config configs/perhead_sweep.yaml --minimum --skip-existing`. ~20 cells × 18.5 min ≈ 6.2 h, likely two sessions.

## 2026-11-25 — q4 (I5 resume): two early reclaims, halted
- Colab refused T4 allocation (`Service Unavailable`) at 19:05 UTC on 11-23 and 06:09 UTC on 11-24; allocation succeeded at 04:48 UTC on 11-25 (~37 h after the 11-23 reclaim).
- Attempt 1 at `086876a` (docs-only commit over `ef98c6d`): setup OK (38 tests), `q3_live.tgz` restored, queue `q4` launched. VM reclaimed ~05:12 UTC during the control gate.
- Attempt 2 (one immediate retry): same steps; VM reclaimed ~05:34 UTC, again during the control gate.
- No new cells. I5 is still 4/24; `results/archive/q3_live.tgz` remains the canonical archive. Keeper logs: `results/archive/q4_keeper_attempt{1,2}.log`.
- Halted per the free-tier rule (second reclaim in a day). Next change: retry the same q4 plan on a later day.

## 2026-11-30 — q4 (I5 resume): two more early reclaims, halted
- T4 allocated at the first try at 11:43 UTC (5 days after the last reclaim); `colab usage` 0.00 units, no active assignments.
- Attempt 3 at `fa56e56` (docs-only commit over `086876a`): setup OK (38 tests), `q3_live.tgz` restored, queue `q4` launched ~11:44. Alive at the 11:45 keeper save; gone by 12:05, during the control gate.
- Attempt 4 (one immediate retry): same steps, queue launched 12:11. Control gate 1 of 2 passes finished by 12:18 (eager reference 7/7, cache path 2/7; GPU 98 %, 65.5 W, SM 705 MHz at 77 °C). Gone by 12:31, during the control gate.
- No new cells. I5 is still 4/24; `results/archive/q3_live.tgz` remains the canonical archive. Keeper logs: `results/archive/q4_keeper_attempt{3,4}.log`.
- Pattern: four sessions in a row (11-25 ×2, 11-30 ×2) reclaimed ~20 min after launch, all during the control gate, including today after 5 days without use. This no longer looks like a used-up daily allowance.
- Halted per the free-tier rule (second reclaim in a day). Next change: decide how to get past ~20-min sessions before retrying q4.

## 2026-11-30 — q4 on Kaggle (I5 resume): control bit-exact cross-platform, I5 24/24, H2 under-powered (floor effect)
- Platform switch (D-007): private dataset `arushb/cot-q4-inputs` (git archive of `1686197` + `q3_live.tgz`), private script kernel `arushb/cot-q4-i5-resume`, GPU T4 ×2 with `CUDA_VISIBLE_DEVICES=0`. Colab stack pinned (torch 2.14.1+cu130, transformers 5.22.1, accelerate 1.15.0, bitsandbytes 0.50.2; Python 3.13.16; NumPy 2.1.3). 38 tests pass.
- Queue q4: `control --config configs/baseline.yaml` → rc 0 in 903 s; `perhead --config configs/perhead_sweep.yaml --minimum --skip-existing` → rc 0 in 23 178 s (6.4 h, 20 cells incl. the cut-off `layer9_head0`). Pushed 16:21 UTC, complete 23:12 UTC.
- Control: PASS — 0/50 mismatches against the Colab-built I1 reference cache, 0 cache-path and 0 sparse-path mismatches, max |Δlogprob| 0.0, accuracy 54 % on the 50-problem control set.
- I5: 20/24 heads Δacc = 0, 4/24 lose one problem (0.33 pt); max mean KL 4.9e-6; no finite KM median. ρ(entropy, Δacc) = −0.40, ρ(top-10 % mass, Δacc) = +0.18; secondary ρ(entropy, KL) = 0.04, ρ(entropy, hazard) = 0.09.
- **Analysis** (local, `python -m src.run analyze` at `1686197` on the merged results): H1 refuted, **H2 under-powered** (registered rule, |ρ| between 0.3 and 0.6; sign opposite to the prediction — Q17), H3 refuted; frontier tables unchanged from 2026-11-23. Outputs: `results/archive/analysis_2026-11-30/` (incl. fig3_perhead_entropy.png).
- Artefacts: `results/archive/q4_kaggle/` (`q4_results.tgz` is now the canonical archive; kernel log `cot-q4-i5-resume.log`; `logs/pip_freeze_kaggle.txt`, `logs/nvidia_smi_kaggle.txt`).
- Next change: PI decisions Q15–Q17, then Milestone 4 (selector table, write-up).

## 2026-12-01 — q5 on Kaggle: X1 tail ablation (exploratory) + answer-level divergence (A10)
- Code: `62d3c3c` (configs `tail8_gsm8k.yaml`, `tail8_arc.yaml`; prediction frozen in `research/experiments/X1_tail_ablation.md` before launch). Kernel `arushb/cot-q5-x1-tail8`, dataset `arushb/cot-q5-inputs` (code + `q4_results.tgz`), same pinned stack as q4. Pushed 02:49 UTC, complete 03:36 UTC.
- Queue: control rc 0 (900 s; PASS, 0/50 reference mismatches); `sweep tail8_gsm8k` rc 0 (1 201 s); `sweep tail8_arc` rc 0 (301 s).
- **GSM8K INT4, tail 8:** 41.7 %, gap **23.0 pt** [17.7, 28.3] (tail 64: 12.3 pt); KM 7; 79 correct→wrong against 10 wrong→correct.
- **ARC INT4, tail 8:** 75.5 %, gap **1.0 pt** [−3.0, 5.0]; divergence rate 45 % (tail 64: 22 %); conversion 0.21.
- Verdict against the frozen prediction: GSM8K ✅; ARC: the exposure reading wins (gap ≤ 7.7 pt), and my recent-key expectation (≥ 5 pt) failed. Caveat: task type differs between ARC and GSM8K.
- New command `python -m src.run answerdiv` (A10 / Q15; tests `tests/test_answer_divergence.py`): answer-level divergence for every deployment cell. Under mild compression, ~30 % of divergences change the answer; sink + window changes 88/300 answers at 0.0 pt net. CSVs: `results/archive/analysis_2026-11-30/answer_divergence.csv`, `results/archive/analysis_2026-12-01/answer_divergence.csv` (with X1).
- Artefacts: `results/archive/q5_kaggle/` (`q5_results.tgz` is now the canonical archive).
- Next change: multi-model replication (design `docs/superpowers/specs/2026-12-01-multimodel-replication-design.md`, awaiting PI approval).

## 2026-12-01 — r1 (X2, SmolLM2-1.7B) attempt 1 on Kaggle: gate passed, baseline OOM
- Code `f8af287`; kernel `arushb/cot-r1-smollm2` built by `tools/kaggle/make_kernel.py`; `RESULTS_ROOT=results_smollm2`. Pushed 04:31 UTC, complete 04:57 UTC. (A stale Kaggle login first blocked the upload; fixed with `kaggle auth login --force`.)
- **Gate PASS** (30 problems, 512 tokens, batch 8): accuracy 46.7 %, no NaN, cap 0 %, run-on 0 %.
- **Baseline FAILED**: CUDA OOM (14.53 GiB in use) in `sparse_attention_forward` during the control's third pass (custom attention at keep 1.0). SmolLM2 has 32 heads and MHA KV (vs Qwen's 12 heads, 2 KV heads); the gate does not exercise the custom path. The queue stopped at the gate rule; no cells ran.
- Fix (plan Task 7 recovery): `batch_size: 4` in both SmolLM2 configs. OLMo-2 stays at 8 (16 heads; estimated ~10 GB peak, close to Qwen's 8–9 GB).

## 2026-12-01 — r1b (X2, SmolLM2-1.7B) on Kaggle: gate + control PASS, 4/4 cells; latency OOM (secondary)
- Code `91eded9` (batch 4); kernel `arushb/cot-r1b-smollm2`, dataset `arushb/cot-r1b-inputs`, `RESULTS_ROOT=results_smollm2`, pinned stack. Pushed 05:00 UTC, complete 07:38 UTC.
- Queue: gate rc 0 (300 s); baseline `--no-difficulty --no-head-stats` rc 0 (2 401 s); latency **rc 1** (301 s); sweep `replication_smollm2 --minimum` rc 0 (6 316 s).
- **Gate PASS**: 46.7 % on 30, no NaN, cap 0 %, run-on 0 %. **Control PASS**: 0 cache-path and 0 sparse-path mismatches, max |Δlogprob| 0.0. `reference_model.txt` = HuggingFaceTB/SmolLM2-1.7B-Instruct; no head_stats.csv, no difficulty parquet.
- **Reference 43.3 %.** INT8 KV 44.3 % (gap −1.0 pt [−2.7, 0.7]); **INT4 KV 44.7 % (gap −1.3 pt [−6.3, 3.3], KM 39)**; NF4 38.3 % (gap 5.0 pt [0.0, 10.0], KM 4, energy 341 vs 294 J = 1.16); sink + window 50 % 45.3 % (gap −2.0 pt [−6.7, 2.7], KM 18, 125/300 answers changed).
- Answer-level divergence: conversion INT8 0.53 [0.36, 0.69], INT4 0.57, NF4 0.61, sink + window 0.48 [0.42, 0.54]; excess conversion INT4 − sink + window 0.09 (Qwen 0.17).
- **Latency failed**: CUDA OOM at B=4, t=8192 (random fp32 MHA cache ≈ 12.9 GB + 6.8 GB fp32 weights). The sweep ran without `latency_model.json`, so SmolLM2's simulated (KV, sparse) energy ratios are NaN. Fix: `run_bench` now skips points that do not fit (`tests/test_latency_bench.py::test_run_bench_skips_points_that_do_not_fit`). SmolLM2's simulated energy is deferred; no prediction uses it.
- Scoring against X2 P1–P9: see `research/experiments/X2_replication.md` (filled in after OLMo-2).
- Artefacts: `results/archive/r1b_kaggle/`; `answer_divergence.csv` under `cot/results_smollm2/figures/`.

## 2026-12-01 — r2 (X2, OLMo-2-1B) on Kaggle + three-model replication analysis
- Code `91501a6` (latency OOM skip); kernel `arushb/cot-r2-olmo2`, dataset `arushb/cot-r2-inputs`, `RESULTS_ROOT=results_olmo2`, batch 8, pinned stack. Pushed 08:15 UTC, complete ≤ 11:03 UTC.
- Queue: gate rc 0 (300 s); baseline rc 0 (1 801 s); latency rc 0 (301 s; skipped B=8 t=8192 and B=16 t=4096, r² 0.996); sweep rc 0 (4 815 s).
- **Gate PASS** 66.7 % (cap 6.7 %, run-on 0 %). **Control PASS** (0/0 mismatches, max |Δlogprob| 0.0). `reference_model.txt` = allenai/OLMo-2-0425-1B-Instruct.
- **Reference 66.0 %.** INT8 KV 65.7 % (gap 0.3); **INT4 KV 68.0 % (gap −2.0 [−5.3, 1.3], KM 62)**; NF4 66.3 % (gap −0.3, KM 8; energy 304 / 201 J = 1.51); **sink + window 50 % 59.0 % (gap 7.0 [2.0, 12.0]; 117 changed, 41 harmful / 20 helpful)**.
- Analysis: `answerdiv` per root; `python -m src.run replication` over Qwen (q5), SmolLM2 (r1b), OLMo-2 (r2) → `results/archive/analysis_replication/` (12-row CSV, fig_replication.png).
- **Against the frozen predictions:** SmolLM2 7/8, OLMo-2 5/8. P6 ✅ (OLMo-2 INT4 relative gap −0.03, excess conversion −0.10); P3 ❌ on OLMo-2 only (net loss under sink + window); P4 ❌ both (conversion 0.41–0.53); P9 ❌ on OLMo-2 (NF4 lossless). Neither "counts against" condition fired.
- Readings (exploratory): answer churn ≫ net change in 3/3 models; INT4-KV fragility is Qwen-specific (both 1:1 models lossless, OLMo-2 at the same head_dim); damage rankings flip across models; NF4 costs 1.15–1.51× energy in all three. Details: `research/experiments/X2_replication.md` §4–6.
- Artefacts: `results/archive/r2_kaggle/`.
