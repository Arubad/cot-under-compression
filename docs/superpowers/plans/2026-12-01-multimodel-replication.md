# Two-model replication Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replicate the core GSM8K-300 cells (fp32 reference, INT8 KV, INT4 KV, NF4, sink + window 50 %) on SmolLM2-1.7B-Instruct and OLMo-2-0425-1B-Instruct, and produce one cross-model table and figure next to Qwen2.5-1.5B.

**Architecture:**
- Each model runs in its own results folder (`RESULTS_ROOT`) through the existing `src.run` commands, with three additions:
  - a 512-token gate run;
  - baseline switches that skip the difficulty labels and the head-statistics recording;
  - a guard that stops a sweep from using another model's reference cache.
- Runs go to Kaggle through a committed kernel generator, so the scratchpad scripts used for q4 and q5 become reusable code.
- A new `replication` command reads the three results folders and writes the comparison.

**Tech Stack:** Python 3.13, torch 2.14.1+cu130, transformers 5.22.1, bitsandbytes 0.50.2, pandas, matplotlib, pytest, Kaggle CLI 2.2.5.

**Spec:** `docs/superpowers/specs/2026-12-01-multimodel-replication-design.md`

## Global Constraints
- **Models:**
  - `HuggingFaceTB/SmolLM2-1.7B-Instruct`: 24 layers, 32 query heads, 32 KV heads.
  - `allenai/OLMo-2-0425-1B-Instruct`: 16 layers, 16 query heads, 16 KV heads.
  - Qwen stays in `results/`, and none of its results are re-run or modified.
- **Precision:** `dtype: float32` and `attn_implementation: eager` for both models.
- **Frozen settings (identical to the Qwen cells):**
  - task: GSM8K, `subset: configs/gsm8k_300_stratified.json`;
  - generation: `max_new_tokens: 512`, `batch_size: 8`, `topk: 16`;
  - KV: `kv_scheme: per_token`, `kv_residual_tokens: 64`;
  - NF4: `weight_compute_dtype: float32`;
  - sink + window: `keep_frac: 0.5`, `sparse_sink_tokens: 4`.
- **System prompt:** none (`system=None`), unchanged from Qwen. No per-model harness patches (stop strings, answer extraction).
- **Gate thresholds:**
  - accuracy ≥ 0.25 on the first 30 subset problems at 512 tokens;
  - no NaN in logprobs;
  - ≤ 10 % of answers hit the 512-token cap;
  - ≤ 10 % of answers run on (a `Question:` after the first `The answer is`).
- **Kaggle:** private datasets and kernels, `--accelerator NvidiaTeslaT4`, `CUDA_VISIBLE_DEVICES=0`, `HF_HOME=/tmp/hf`, and the pinned stack from q4. One kernel per model, SmolLM2 first.
- **Energy:** reference and NF4 are measured once each with the NVML counter, labelled "single run". Energy is compared only within a model (as a ratio), never pooled across models.
- **Labels:** the replication cells are exploratory. `X2_replication.md` is frozen and signed off by the PI before any replication kernel launches.

## Review Focus
1. **`RESULTS_ROOT` unset or wrong on a run:** a sweep would score against Qwen's reference cache. The expected behaviour is a hard stop. → Task 1, `test_reference_model_guard_*`.
2. **Answers formatted with markdown** (`**The answer is 18.**`) or followed by new `Question:` blocks: the gate must count run-on correctly and not crash. → Task 2, `test_run_on_*`.
3. **A cell folder missing from one model** (for example a crashed NF4 run): the summary should still build, with NaN for that row. → Task 4, `test_replication_table_missing_cell`.
4. **A failure in the gate or baseline command on Kaggle:** later commands must not run against a half-built cache. → Task 5, `test_kernel_stops_on_gate_failure`.
5. **SmolLM2 runs out of memory at batch 8** (MHA, ~4.3 GB KV): the gate catches it. The recovery is a config change to `batch_size: 4` and a relaunch. That's operational, so there's no unit test; it's covered in Task 7.

---

### Task 1: Baseline switches and the reference-model guard

**Files:**
- Modify: `src/run.py`. In `cmd_baseline` (lines ~279–325): the two switches and writing `cache/reference_model.txt`. In `run_cell` (~182): the guard. In `main`: extract `build_parser()`.
- Test: `tests/test_replication_harness.py`

**Interfaces:**
- Produces:
  - `build_parser() -> argparse.ArgumentParser`. `baseline` gains `--no-difficulty` and `--no-head-stats`, both store_true.
  - `check_reference_model(cache_dir: str, model_name: str) -> None` raises `RuntimeError` on a mismatch. If `reference_model.txt` is missing it does nothing, because Qwen's cache predates the file.
  - With the switches, `cmd_baseline` writes `<cache>/reference_model.txt` (the model name) and never writes `difficulty_<task>.parquet` or `head_stats.csv`.

- [ ] **Step 1: Write the failing tests.** All of them go in `tests/test_replication_harness.py`:
  - `test_baseline_flags_parse`: `build_parser().parse_args(["baseline","--config","c.yaml","--no-difficulty","--no-head-stats"])` has `no_difficulty is True` and `no_head_stats is True`. Without the flags both are False.
  - `test_reference_model_guard_mismatch`: write `tmp_path/"reference_model.txt"` containing `allenai/OLMo-2-0425-1B-Instruct`; `check_reference_model(str(tmp_path), "HuggingFaceTB/SmolLM2-1.7B-Instruct")` raises `RuntimeError` whose message contains both names.
  - `test_reference_model_guard_match_and_missing`: no error for a matching name, and no error when the file is absent.
- [ ] **Step 2: Run them and confirm they fail.** `.venv/bin/python -m pytest -q tests/test_replication_harness.py`. Expected: ImportError / AttributeError.
- [ ] **Step 3: Implement.**
  - Move the parser construction from `main` into `build_parser()`; `main` calls it.
  - In `cmd_baseline`:
    - With `--no-head-stats`, call `apply_sparse(model, SparseConfig(method="none"))` (the plain path the control uses) instead of `record_entropy=True`, and skip `stats_frame` and `head_stats.csv`. `n_heads_recorded` is 0.
    - With `--no-difficulty`, skip `pass_at_k_labels`, `cheap_features` and the parquet; `difficulty_counts` is `{}`.
    - Always write `reference_model.txt` next to the fp16 cache.
  - In `run_cell`, call `check_reference_model(_cache_dir(), cfg["model"]["name"])` before generating.
- [ ] **Step 4: Run the full suite.** `.venv/bin/python -m pytest -q tests`. Expected: everything passes (39 + 3, 1 skipped).
- [ ] **Step 5: Commit.** `git commit -m "baseline: --no-difficulty/--no-head-stats; guard sweeps against another model's reference cache"`

### Task 2: The 512-token gate run

**Files:**
- Create: `src/harness/gate.py`
- Modify: `src/run.py`. Add `cmd_gate` and register `gate --config C --n N` (default N 30) in `build_parser`.
- Test: `tests/test_replication_harness.py`

**Interfaces:**
- Produces:
  - `has_run_on(text: str) -> bool`: True if `Question:` appears after the first case-insensitive match of `the answer is`. Markdown asterisks are ignored.
  - `gate_verdict(records: List[Dict], max_new_tokens: int, min_acc: float = 0.25, max_cap_frac: float = 0.10, max_runon_frac: float = 0.10) -> Dict`. It returns the keys `accuracy`, `nan_in_logprobs`, `cap_frac`, `runon_frac`, `passed`, and `reasons` (a list of strings naming each failed threshold).
  - `cmd_gate` runs the reference (no sparse recording) on `_problems(cfg)[:n]`, writes `<cache>/gate.json`, and raises `SystemExit` if `passed` is False.

- [ ] **Step 1: Write the failing tests.**
  - `test_run_on_detects_new_question`: `has_run_on("2+2=4. The answer is 4.\n\nQuestion: A farmer ...")` is True.
  - `test_run_on_markdown_and_clean`: `has_run_on("so **The answer is 18.**")` is False, and `has_run_on("**The answer is 18.** Question: next")` is True.
  - `test_gate_verdict_thresholds`: 10 records (`correct`, `n_gen`, `text`, `topk_logprobs`). 3 are correct, 1 has `n_gen == 512`, none run on. The result has `accuracy == 0.3`, `cap_frac == 0.1` and `passed is True`.
  - `test_gate_verdict_fails_each_reason`: 2 of 10 correct → `"accuracy"` in `reasons`. Two records at the cap → `"cap_frac"`. One record with a `nan` logprob → `"nan_in_logprobs"`. In each case `passed is False`.
- [ ] **Step 2: Run them and confirm they fail.**
- [ ] **Step 3: Implement** `src/harness/gate.py` (numpy only) and `cmd_gate` as specified.
- [ ] **Step 4: Run the full suite.** Expected: everything passes.
- [ ] **Step 5: Commit.** `git commit -m "gate: 512-token go/no-go run for a new model"`

### Task 3: Model configs

**Files:**
- Create: `configs/models/smollm2_1p7b.yaml` and `configs/models/olmo2_1b.yaml`. Each is a copy of `configs/baseline.yaml` with `model.name`, `model.n_layers` and `model.n_heads` changed, and `experiment_id: I1_baseline`. That ID is kept on purpose: `reference_energy_j()` looks it up, and the per-model `RESULTS_ROOT` keeps it apart from Qwen's.
- Create: `configs/replication_smollm2.yaml` and `configs/replication_olmo2.yaml`. Each is the matching model config with `experiment_id: R1_core`, an `expected` text pointing at `research/experiments/X2_replication.md` §2, and `cells_minimum`:
  `[{kv_bits: 8}, {kv_bits: 4}, {weight_bits: 4}, {sparsifier: sink_window, keep_frac: 0.5}]`.
- Modify: `src/run.py`. Add `"R1_core"` to `ANSWERDIV_EXPERIMENTS`.
- Test: `tests/test_replication_harness.py`

**Interfaces:**
- Produces: four config files whose resolved cell folders are `kv_bits8`, `kv_bits4`, `weight_bits4` and `sparsifiersink_window_keep_frac0p5` under `R1_core/`.

- [ ] **Step 1: Write the failing test.** `test_replication_configs_frozen_settings`, parametrised over the two replication configs: `load_yaml` → `resolve(base_without_cells, cell)` for each cell. Assert:
  - `model.dtype == "float32"`, `generation.max_new_tokens == 512`, `generation.batch_size == 8`;
  - `task.subset == "configs/gsm8k_300_stratified.json"`;
  - `intervention.kv_scheme == "per_token"`, `kv_residual_tokens == 64`, `weight_compute_dtype == "float32"`, `sparse_sink_tokens == 4`;
  - `cell_name` values equal the four folder names above;
  - `model.name`, `n_layers` and `n_heads` equal the Global Constraints values.

  Assert the same model fields on the two `configs/models/*.yaml`.
- [ ] **Step 2: Run it and confirm it fails** (the files are missing).
- [ ] **Step 3: Create the four configs** and the `ANSWERDIV_EXPERIMENTS` entry.
- [ ] **Step 4: Run the full suite.** Expected: everything passes.
- [ ] **Step 5: Commit.** `git commit -m "configs: SmolLM2-1.7B and OLMo-2-1B baseline + R1_core replication cells"`

### Task 4: The cross-model `replication` command

**Files:**
- Create: `src/analysis/replication.py`
- Modify: `src/run.py`. Register `replication --root LABEL=PATH` (repeatable) `--out DIR`.
- Test: `tests/test_replication_table.py`

**Interfaces:**
- Consumes: `answer_level_divergence` (`src/metrics/divergence.py`); the metrics.json layout (`acc_mean`, `accuracy.gap_to_fp16.{mean,lo,hi}`, `divergence.km_median_first_divergence.mean`, `cost.measured_energy_j_per_problem`, `cost.energy_j_per_problem`, `cost.simulated` or `simulated_energy`).
- Produces:
  - `CELL_PATHS: Dict[str, List[Tuple[str, str]]]` maps `kv8`, `kv4`, `nf4` and `sink_window50` to candidate `(experiment, cell_dir)` pairs, with the Qwen I-series paths first and the `R1_core` paths second.
  - `MODEL_INFO`: label → `(hf_name, q_heads, kv_heads, head_dim)`, for `qwen2.5-1.5b` (12, 2, 128), `smollm2-1.7b` (32, 32, 64) and `olmo2-1b` (16, 16, 128).
  - `replication_table(roots: Dict[str, str]) -> pd.DataFrame` has one row per (model, cell) and these columns:
    - `model`, `cell`, `kv_sharing`, `head_dim`;
    - `ref_acc`, `acc`, `gap`, `gap_lo`, `gap_hi`, `rel_gap` (= gap / ref_acc);
    - `km_median`, `divergence_rate`, `conversion_rate`, `n_changed`, `net_change`;
    - `energy_ratio` (cell energy / reference measured energy) and `energy_measured` (bool). Energy source per root:
      - If `cache/energy_repeats.json` exists (Qwen), use its medians for the reference (`weight_bits16_kv_bits16*`) and for NF4 (`weight_bits4*`).
      - Otherwise use `I1_baseline/single` `cost.measured_energy_j_per_problem`, falling back to `cost.energy_j_per_problem`, and the cell's own measured or simulated energy.
      - Add `test_replication_energy_prefers_repeats`: in a root with an `energy_repeats.json` of reference median 224 and NF4 median 258, the nf4 `energy_ratio == 258/224`.
    - `excess_conversion`, filled on `kv4` rows only: kv4 conversion minus sink_window50 conversion for the same model.
  - `write_replication(roots, out_dir) -> str` writes `replication_table.csv` and `fig_replication.png`. The figure has two panels: `rel_gap` for kv4 and nf4 per model, and `excess_conversion` per model. The x tick labels show the model and `kv_sharing`. It returns the CSV path.

- [ ] **Step 1: Write the failing tests.** Use a fixture that builds two synthetic roots in `tmp_path`, each with `cache/fp16_gsm8k.parquet` (4 problems: `id`, `gen_tokens`, `pred`, `correct`), `I1_baseline/single/metrics.json`, and cells with `metrics.json` plus `generations.parquet`.
  - `test_replication_table_values`: in the `R1_core` root, the reference accuracy is 0.75 and kv4's is 0.5 with gap 0.25, so `rel_gap == 0.25/0.75`. kv4 diverges on 4 of 4 with 2 answers changed, and sink_window50 diverges on 2 with 0 changed, so `conversion_rate` is 0.5 and 0.0 and `excess_conversion == 0.5` on the kv4 row. `kv_sharing` is 6.0 for qwen and 1.0 for smollm2.
  - `test_replication_table_missing_cell`: delete the `weight_bits4` folder from one root. The nf4 row for that model exists with NaN `acc`, and no exception is raised.
  - `test_write_replication_outputs`: both files exist, and the CSV has 8 rows (2 models × 4 cells).
- [ ] **Step 2: Run them and confirm they fail.**
- [ ] **Step 3: Implement** `src/analysis/replication.py` and the CLI wiring. Use matplotlib `Agg`. Short labels: use `MODEL_INFO` keys.
- [ ] **Step 4: Run the full suite.** Expected: everything passes.
- [ ] **Step 5: Commit.** `git commit -m "replication: cross-model table and figure"`

### Task 5: The Kaggle kernel generator

**Files:**
- Create: `tools/kaggle/make_kernel.py`. It generalises the q4 and q5 scratchpad runners; the runner body is copied from `run_q5.py`, at `/private/tmp/claude-501/-Users-arushlalitkumarbadhe-Desktop-cot-under-compression/cc035076-e4a8-462c-bdf1-07c5b2973e87/scratchpad/k5kernel/run_q5.py`.
- Test: `tests/test_make_kernel.py`

**Interfaces:**
- Produces:
  - `render_runner(qid: str, queue: List[str], results_dirname: str, archive_name: Optional[str], gates: int) -> str`. It returns the kernel's Python source. The first `gates` commands stop the queue on a non-zero exit code. `RESULTS_ROOT=/kaggle/working/cot/<results_dirname>`. It restores the archive only if `archive_name` is set. It packs `/kaggle/working/<qid>_results.tgz` after each command, and the pinned stack lines are kept verbatim.
  - `build(out: str, user: str, qid: str, slug: str, queue: List[str], results_dirname: str, archive: Optional[str], gates: int) -> Tuple[str, str]` writes `<out>/data/` (`repo.tgz.bin` from `git archive HEAD` + `GIT_COMMIT`, the optional archive as `<name>.bin`, and `dataset-metadata.json` with id `<user>/cot-<qid>-inputs`) and `<out>/kernel/` (`run_<qid>.py`, and `kernel-metadata.json` with id `<user>/cot-<qid>-<slug>`, `is_private: true`, `enable_gpu: true`, `enable_internet: true`, `kernel_type: "script"`). It refuses to run on a dirty tracked tree, as `ship.sh` does. It returns `(data_dir, kernel_dir)`.
  - CLI: `python tools/kaggle/make_kernel.py --qid r1 --slug smollm2 --results-dir results_smollm2 --gates 2 --cmd "..." --cmd "..." --out DIR`.

- [ ] **Step 1: Write the failing tests.**
  - `test_render_runner_parses_and_pins`: `ast.parse` succeeds. The source contains each queue command, `results_smollm2`, `CUDA_VISIBLE_DEVICES`, `torch==2.14.1`, `transformers==5.22.1` and `bitsandbytes==0.50.2`.
  - `test_kernel_stops_on_gate_failure`: the source contains the gate rule (`i < GATES`) and `GATES = 2`.
  - `test_render_runner_no_archive`: with `archive_name=None`, the source has no restore step (no `find(` for an archive).
- [ ] **Step 2: Run them and confirm they fail.**
- [ ] **Step 3: Implement `tools/kaggle/make_kernel.py`.** The runner is a template string with these placeholders: `QID`, `QUEUE`, `RESULTS_DIR`, `ARCHIVE`, `GATES`.
- [ ] **Step 4: Run the full suite.** Expected: everything passes.
- [ ] **Step 5: Commit, and update the memory note `kaggle-kernel-flow`** to point at the generator. `git commit -m "tools/kaggle: kernel + dataset generator (q4/q5 flow as code)"`

### Task 6: Freeze the X2 predictions (needs the PI's sign-off)

**Files:**
- Create: `research/experiments/X2_replication.md`, following the X1 layout.
- Modify: `research/decisions.md`, adding D-008 (the replication design, per-model `RESULTS_ROOT`, the `I1_baseline` ID kept per model root, and the energy policy).

- [ ] **Step 1: Draft §2 with numeric predictions per model**, using the spec's yardsticks:
  - relative INT4-KV gap (Qwen 0.19);
  - excess conversion (Qwen kv4 0.50 − sink_window 0.33 = 0.17);
  - the churn criterion (net CI covers 0 *and* ≥ 10 % of answers changed);
  - NF4/reference energy ratio > 1 (Qwen 1.15);
  - the conversion floor 0.3 ± 0.1.

  State the sharing hypothesis as **OLMo-2 rel. gap < Qwen's** (the clean pair, same head_dim), and the SmolLM2 head_dim confound.
- [ ] **Step 2: Show the PI the predictions and wait for sign-off.** No replication kernel launches before it.
- [ ] **Step 3: Commit** with "prediction frozen <date>, before launch".

### Task 7: Run SmolLM2 on Kaggle

- [ ] **Step 1: Generate the kernel.**
  `python tools/kaggle/make_kernel.py --qid r1 --slug smollm2 --results-dir results_smollm2 --gates 2 --cmd "gate --config configs/models/smollm2_1p7b.yaml --n 30" --cmd "baseline --config configs/models/smollm2_1p7b.yaml --no-difficulty --no-head-stats" --cmd "latency --config configs/models/smollm2_1p7b.yaml" --cmd "sweep --config configs/replication_smollm2.yaml --minimum --skip-existing" --out <scratchpad>/r1`
  The gate and the baseline are the two gating commands. No archive.
- [ ] **Step 2: Create the dataset, wait for it to be `ready`, and push the kernel.** `kaggle datasets create -p <data>`, then `kaggle kernels push -p <kernel> --accelerator NvidiaTeslaT4`.
- [ ] **Step 3: Wait in the background** on `kaggle kernels status` until it reaches a terminal state (expect about 3 h). Then download it: `kaggle kernels output arushb/cot-r1-smollm2 -p results/archive/r1_kaggle`.
- [ ] **Step 4: Verify.**
  - `logs/r1.status` shows rc 0 for all 4 commands.
  - `cache/gate.json` has `passed: true`.
  - `cache/control.json` has `passed: true` (control without a reference: the cache and sparse paths are bit-exact).
  - `reference_model.txt` names SmolLM2.
  - There is no `head_stats.csv` or `difficulty_gsm8k.parquet`.
  - There are 4 `R1_core/*/metrics.json`.

  If the gate failed with an OOM: set `batch_size: 4` in both SmolLM2 configs, commit, and rerun from Step 1. If it failed on accuracy, NaN or run-on: stop and report to the PI (spec §5.7).
- [ ] **Step 5: Record** the EXPERIMENT_LOG entry and the compute-ledger row, then commit.

### Task 8: Run OLMo-2 on Kaggle
- [ ] **Step 1–5:** the same as Task 7, with `--qid r2 --slug olmo2 --results-dir results_olmo2`, the `olmo2_1b.yaml` and `replication_olmo2.yaml` configs, and output to `results/archive/r2_kaggle`. Start only after Task 7's verification, so a harness problem is found on one model, not two.

### Task 9: Cross-model analysis and write-up
- [ ] **Step 1: Run `answerdiv`** on each root: `results/archive/r1_kaggle/cot/results_smollm2` and `.../r2_kaggle/cot/results_olmo2`.
- [ ] **Step 2: Run the replication command.**
  `.venv/bin/python -m src.run replication --root qwen2.5-1.5b=results/archive/q5_kaggle/cot/results --root smollm2-1.7b=results/archive/r1_kaggle/cot/results_smollm2 --root olmo2-1b=results/archive/r2_kaggle/cot/results_olmo2 --out results/archive/analysis_replication`
  Expected: a 12-row CSV and the figure.
- [ ] **Step 3: Fill in X2 §4–6** (the result table against each frozen prediction, the interpretation with the head_dim confound, and next steps). Update ROADMAP and EXPERIMENT_LOG, then commit.
