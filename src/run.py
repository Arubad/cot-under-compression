"""Command-line entry point.  Every notebook is a thin wrapper around these commands.

  python -m src.run make_subset --config configs/baseline.yaml          # tertile boundaries + 300-problem stratified subset (once)
  python -m src.run baseline    --config configs/baseline.yaml          # I1: FP16 cache, zero-change control, difficulty labels, head stats, power
  python -m src.run control     --config configs/baseline.yaml          # the zero-change control alone (re-run after every harness change)
  python -m src.run sweep       --config configs/kv_sweep.yaml [--minimum] [--skip-existing]     # I2 / I3 / I4 / I6 cells
  python -m src.run perhead     --config configs/perhead_sweep.yaml [--minimum]                  # I5: every head of the 6-layer subset
  python -m src.run frontier    --config configs/frontier.yaml          # I7: selector table + energy repeats on headline configs
  python -m src.run analyze     [--results results]                     # pre-registered tests + figures
  python -m src.run smoke                                               # 30 problems, 64 tokens, every code path
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .common.config import cell_name, config_hash, iter_cells, load_yaml, parse_cell, resolve, run_dir
from .common.explog import finish_entry, start_entry
from .common.kaggle_env import hf_cache_dir, import_previous_results, resolve_dtype, results_root, torch_device
from .common.seed import seed_everything


# ----------------------------------------------------------------------------- shared helpers

def _cache_dir() -> str:
    d = os.path.join(results_root(), "cache")
    os.makedirs(d, exist_ok=True)
    return d


def _fp16_path(task: str) -> str:
    return os.path.join(_cache_dir(), f"fp16_{task}.parquet")


def write_reference(records: List[Dict], task: str, model_name: str) -> None:
    """Write a reference cache.  reference_model.txt goes first, so a crash between the two writes
    cannot leave a reference parquet that the model guard would read as Qwen's."""
    with open(os.path.join(_cache_dir(), "reference_model.txt"), "w") as f:
        f.write(model_name + "\n")
    pd.DataFrame(records).to_parquet(_fp16_path(task), index=False)


def load_fp16_records(task: str) -> List[Dict]:
    p = _fp16_path(task)
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} missing: run `python -m src.run baseline` first")
    return pd.read_parquet(p).to_dict("records")


LEGACY_REFERENCE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def check_reference_model(cache_dir: str, model_name: str) -> None:
    """Refuse to score a cell against another model's reference cache (replication design, anti-goal 4).
    A cache with a reference parquet but no reference_model.txt predates the file, so it was built by
    Qwen2.5-1.5B.  A cache with neither has no reference yet and is accepted."""
    import glob

    p = os.path.join(cache_dir, "reference_model.txt")
    if not os.path.exists(p) and not glob.glob(os.path.join(cache_dir, "fp16_*.parquet")):
        return
    ref = LEGACY_REFERENCE_MODEL
    if os.path.exists(p):
        with open(p) as f:
            ref = f.read().strip()
    if ref != model_name:
        raise RuntimeError(f"reference cache in {cache_dir} was built by {ref}, but this cell runs {model_name}; set RESULTS_ROOT per model")


def _problems(cfg: Dict):
    from .harness.data import load_task

    t = cfg["task"]
    subset = t.get("subset") if t["dataset"] == "gsm8k" else None
    return load_task(t["dataset"], subset, t.get("n"))


def _meta_frame(cfg: Dict, problems) -> pd.DataFrame:
    """id, tertile, stratum for the problems of this task."""
    from .harness.data import SUBSET_PATH, assign_tertile, load_tertiles

    ids = [p["id"] for p in problems]
    tert = {}
    if cfg["task"]["dataset"] == "gsm8k" and os.path.exists(SUBSET_PATH):
        with open(SUBSET_PATH) as f:
            tert = json.load(f).get("tertile", {})
    df = pd.DataFrame({"id": ids, "tertile": [int(tert.get(i, 1)) for i in ids]})
    dpath = os.path.join(_cache_dir(), f"difficulty_{cfg['task']['dataset']}.parquet")
    if os.path.exists(dpath):
        df = df.merge(pd.read_parquet(dpath)[["id", "stratum", "n_correct"]], on="id", how="left")
    else:
        df["stratum"] = "unknown"
    return df


def _load_model(cfg: Dict, quant_config=None):
    from .harness.generate import load_model

    device = torch_device()
    dtype = resolve_dtype(cfg["model"].get("dtype", "auto"))
    return load_model(cfg["model"]["name"], dtype, device, cfg["model"].get("attn_implementation", "eager"), quant_config)


def _expected(cfg) -> str:
    c = cfg.get("_cell", {})
    e = cfg.get("expected", {})
    if isinstance(e, dict):
        for k, v in c.items():
            if f"{k}={v}" in e:
                return e[f"{k}={v}"]
        return e.get("default", "")
    return str(e)


def _latency_model(cfg: Dict) -> Optional[Dict]:
    p = os.path.join(_cache_dir(), "latency_model.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None


def _fit_latency_model(records: List[Dict], model, cfg: Dict, watts: float) -> Dict:
    from .frontier.pareto import fit_latency_model
    from .interventions.kv_quant import kv_bytes
    from .interventions.weight_quant import weight_bytes

    mc = model.config
    n_layers, n_kv, head_dim = mc.num_hidden_layers, mc.num_key_value_heads, mc.hidden_size // mc.num_attention_heads
    kv_per_tok = kv_bytes(n_layers, n_kv, head_dim, 1, 16)
    wb = weight_bytes(model)
    # per-batch timing: per-token seconds vs mean sequence length of that batch
    by_batch: Dict[float, List] = {}
    for r in records:
        by_batch.setdefault(r["wall_s_batch"], []).append(r)
    seq, per_tok = [], []
    for wall, rs in by_batch.items():
        steps = max(r["n_gen"] for r in rs)
        if steps < 8:
            continue
        seq.append(float(np.mean([r["prompt_tokens"] + r["n_gen"] / 2 for r in rs])))
        per_tok.append(wall / steps / len(rs))  # per sequence-token (batch amortised)
    fit = fit_latency_model(seq, per_tok, wb, kv_per_tok) if len(seq) >= 3 else {"bandwidth_bytes_per_s": float("nan"), "overhead_s": float("nan"), "r2": float("nan"), "kv_exceeds_weights_at_tokens": float("nan")}
    fit.update({"w_bytes": wb, "kv_bytes_per_token_fp16": kv_per_tok, "watts": watts, "n_layers": n_layers, "n_kv_heads": n_kv, "head_dim": head_dim})
    # Diagnostic only: this in-run fit cannot identify bandwidth at GSM8K lengths (SMOKE-04).  The cost
    # model for simulated cells comes from `python -m src.run latency` (latency_model.json).
    fit["source"] = "in_run_fit_diagnostic"
    with open(os.path.join(_cache_dir(), "latency_model_inrun.json"), "w") as f:
        json.dump(fit, f, indent=2)
    return fit


def _keep_frac_eff(cfg: Dict) -> float:
    """Fraction of cached keys actually read.  GQA: masking a subset of query heads saves no KV reads."""
    i = cfg["intervention"]
    if i.get("sparsifier", "none") == "none" or float(i.get("keep_frac", 1.0)) >= 1.0 or i.get("head") is not None:
        return 1.0
    n_layers = int(cfg["model"].get("n_layers", 28))
    layers = i.get("layer")
    frac_layers = 1.0 if layers is None else (len(layers) if isinstance(layers, list) else 1) / n_layers
    return 1.0 - (1.0 - float(i["keep_frac"])) * frac_layers


def reference_energy_j(task: str) -> Optional[float]:
    """Measured energy per problem of the reference: the I8 repeat median if it exists, else I1."""
    p = os.path.join(_cache_dir(), "energy_repeats.json")
    if os.path.exists(p):
        with open(p) as f:
            reps = json.load(f)
        for k, v in reps.items():
            if k.startswith("weight_bits16_kv_bits16") and task == "gsm8k":
                return float(v["median"])
    for root in (os.path.join(results_root(), "I1_baseline", "single"), os.path.join(results_root(), f"I0_reference_{task}", "single")):
        mp = os.path.join(root, "metrics.json")
        if os.path.exists(mp):
            with open(mp) as f:
                m = json.load(f)
            if task == "gsm8k" or root.endswith(f"I0_reference_{task}/single"):
                return float(m["cost"].get("measured_energy_j_per_problem", m["cost"]["energy_j_per_problem"]))
    return None


def _simulated_cost(cfg: Dict, lm: Dict, records: List[Dict], ref: List[Dict]) -> Dict:
    """Ratios of modelled decode cost (cell / reference) for fake-quant KV and sparse cells (D-004, Q14).

    Energy = measured reference energy per problem x ratio, so token inflation enters through the cell's
    own generation lengths and the fake-quant cache's bookkeeping overhead never enters the number.
    Combined weight-quantised + simulated cells are not modelled (NaN)."""
    from .harness.latency_bench import cost_ratio

    i = cfg["intervention"]
    if int(i.get("weight_bits", 16)) < 16:
        return {"ratio_bandwidth": float("nan"), "ratio_eager": float("nan")}
    B = int(cfg["generation"]["batch_size"])
    kw = dict(kv_bits=int(i.get("kv_bits", 16)), keep_frac_eff=_keep_frac_eff(cfg), residual_tokens=int(i.get("kv_residual_tokens", 64)))
    by = {r["id"]: r for r in ref}
    cp, cg = [r["prompt_tokens"] for r in records], [r["n_gen"] for r in records]
    rp, rg = [by[r["id"]]["prompt_tokens"] for r in records if r["id"] in by], [by[r["id"]]["n_gen"] for r in records if r["id"] in by]
    return {f"ratio_{k}": cost_ratio(lm, B, cp, cg, rp, rg, kv_ref=k, **kw) for k in ("bandwidth", "eager")}


# ----------------------------------------------------------------------------- one cell

def run_cell(cfg: Dict, skip_existing: bool = False) -> Optional[Dict]:
    from .harness.generate import run_generation
    from .harness.power import PowerMeter
    from .interventions import build_intervention
    from .interventions.sparsify import apply_sparse
    from .metrics.accuracy import accuracy_table
    from .metrics.divergence import divergence_summary

    d = run_dir(cfg)
    if skip_existing and os.path.exists(os.path.join(d, "metrics.json")):
        print("skip existing", d)
        return None
    check_reference_model(_cache_dir(), cfg["model"]["name"])
    seed_everything(int(cfg.get("seed", 0)))
    meta = start_entry(cfg, d, _expected(cfg))
    task = cfg["task"]["dataset"]
    problems = _problems(cfg)
    pmeta = _meta_frame(cfg, problems)
    i0 = cfg["intervention"]
    is_reference = int(i0.get("weight_bits", 16)) >= 16 and int(i0.get("kv_bits", 16)) >= 16 and (i0.get("sparsifier", "none") == "none" or float(i0.get("keep_frac", 1.0)) >= 1.0)
    if os.path.exists(_fp16_path(task)):
        fp16 = load_fp16_records(task)
    elif is_reference:
        fp16 = None  # first reference run on a new task (e.g. ARC, I6) becomes that task's reference cache
    else:
        raise FileNotFoundError(f"{_fp16_path(task)} missing: run the reference cell of this task first")
    quant, cache_factory, sp = build_intervention(cfg["intervention"])
    tok, model = _load_model(cfg, quant)
    apply_sparse(model, sp)
    g = cfg["generation"]
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    with PowerMeter(poll_hz=float(cfg["cost"]["poll_hz"]), fallback_w_active=float(cfg["cost"].get("fallback_w_active", 70.0))) as pm:
        records = run_generation(model, tok, problems, task, int(g["max_new_tokens"]), int(g["batch_size"]), topk=int(g.get("topk", 16)), cache_factory=cache_factory, desc=cell_name(cfg.get("_cell", {})))
    apply_sparse(model, type(sp)(method="none"))
    if fp16 is None:
        write_reference(records, task, cfg["model"]["name"])
        fp16 = records
    acc = accuracy_table(records, pmeta, fp16, n_boot=int(cfg["metrics"]["bootstrap_resamples"]))
    div = divergence_summary(records, fp16)
    per_problem = div.pop("per_problem")
    n_tok = sum(r["n_gen"] for r in records)
    pw = pm.summary()
    cost = {"measured_energy_j_per_problem": pw["energy_j"] / len(records), "polled_energy_j_per_problem": pw["polled_energy_j"] / len(records), "energy_source": pw["energy_source"], "wall_s": pw["wall_s"], "tokens_per_s": n_tok / max(1e-9, pw["wall_s"]), "mean_w": pw["mean_w"], "peak_mem_gb": (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else float("nan")}
    i = cfg["intervention"]
    simulated = (int(i.get("kv_bits", 16)) < 16 and i.get("kv_backend", "fake") == "fake") or (i.get("sparsifier", "none") != "none" and float(i.get("keep_frac", 1.0)) < 1.0)
    lm = _latency_model(cfg)
    if simulated:
        # Never the measured number: fake-quant / masked cells run at reference speed (plus fake-quant
        # overhead), so their wall-clock energy is not the intervention's energy.
        e_ref = reference_energy_j(task)
        ratios = _simulated_cost(cfg, lm, records, fp16) if lm else {"ratio_bandwidth": float("nan"), "ratio_eager": float("nan")}
        cost.update(ratios)
        cost["reference_energy_j_per_problem"] = e_ref if e_ref is not None else float("nan")
        cost["energy_j_per_problem"] = (e_ref * ratios["ratio_bandwidth"]) if e_ref is not None else float("nan")       # primary (Q14)
        cost["energy_j_per_problem_eager"] = (e_ref * ratios["ratio_eager"]) if e_ref is not None else float("nan")    # secondary
        cost["simulated"] = True
    else:
        cost["energy_j_per_problem"] = cost["measured_energy_j_per_problem"]
        cost["energy_j_per_problem_eager"] = cost["measured_energy_j_per_problem"]
        cost["simulated"] = False
    pd.DataFrame(records).drop(columns=["topk_ids", "topk_logprobs"]).assign(**{k: [r[k] for r in per_problem] for k in ("first_divergence", "mean_kl_before_divergence", "argmax_agreement")}).to_parquet(os.path.join(d, "generations.parquet"), index=False)
    metrics = {"accuracy": acc, "divergence": div, "cost": cost, "n_problems": len(records), "acc_mean": acc["accuracy"]["mean"], "gap_to_fp16": acc.get("gap_to_fp16", {}).get("mean"), "median_first_div": div["median_first_divergence"].get("mean"), "energy_j_per_problem": cost["energy_j_per_problem"], "simulated_energy": cost["simulated"]}
    meta["cell_name"] = cell_name(cfg.get("_cell", {}))
    finish_entry(meta, metrics)
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return metrics


# ----------------------------------------------------------------------------- commands

def cmd_make_subset(args):
    from .harness.data import make_subset

    cfg = load_yaml(args.config)
    print(make_subset(cfg["model"]["name"], int(cfg["task"].get("subset_size", 300)), int(cfg.get("seed", 0))))


def cmd_control(args, cfg: Optional[Dict] = None, model_tok=None):
    from .harness.control import zero_change_control

    cfg = cfg or load_yaml(args.config)
    problems = _problems(cfg)[: int(cfg["baseline"].get("control_problems", 50))]
    tok, model = model_tok or _load_model(cfg)
    g = cfg["generation"]
    ref = load_fp16_records(cfg["task"]["dataset"]) if os.path.exists(_fp16_path(cfg["task"]["dataset"])) and not getattr(args, "no_reference", False) else None
    res = zero_change_control(model, tok, problems, cfg["task"]["dataset"], int(g["max_new_tokens"]), int(g["batch_size"]), reference_records=ref)
    with open(os.path.join(_cache_dir(), "control.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("ZERO-CHANGE CONTROL:", json.dumps(res, indent=2))
    if not res["passed"]:
        raise SystemExit("zero-change control FAILED; no sweep may run until it passes")
    return res


def cmd_baseline(args):
    """I1: FP16 greedy cache + control + difficulty labels + head statistics + latency model."""
    from .harness.difficulty import cheap_features, pass_at_k_labels
    from .harness.generate import run_generation
    from .harness.power import PowerMeter
    from .interventions.sparsify import SparseConfig, apply_sparse
    from .metrics.accuracy import accuracy_table
    from .metrics.entropy import stats_frame

    cfg = resolve(load_yaml(args.config), {})
    cfg["logging"]["output_dir"] = results_root(cfg["logging"].get("output_dir", "results"))
    task = cfg["task"]["dataset"]
    problems = _problems(cfg)
    tok, model = _load_model(cfg)
    g = cfg["generation"]
    cmd_control(args, cfg, (tok, model))
    d = run_dir(cfg)
    meta = start_entry(cfg, d, _expected(cfg))

    # FP16 greedy cache, with head statistics recorded in the same pass unless --no-head-stats (clean energy run)
    head_stats = not getattr(args, "no_head_stats", False)
    apply_sparse(model, SparseConfig(method="none", record_entropy=head_stats))
    with PowerMeter(poll_hz=float(cfg["cost"]["poll_hz"]), fallback_w_active=float(cfg["cost"].get("fallback_w_active", 70.0))) as pm:
        fp16 = run_generation(model, tok, problems, task, int(g["max_new_tokens"]), int(g["batch_size"]), topk=int(g.get("topk", 16)), desc="I1 reference greedy")
    from .interventions import sparsify as _sp

    stats = stats_frame(_sp.SPARSE.summary()) if head_stats else pd.DataFrame()
    apply_sparse(model, SparseConfig(method="none"))
    if head_stats:
        stats.to_csv(os.path.join(_cache_dir(), "head_stats.csv"), index=False)
    write_reference(fp16, task, cfg["model"]["name"])
    pw = pm.summary()
    lm = _fit_latency_model(fp16, model, cfg, pw["mean_w"] if np.isfinite(pw["mean_w"]) else float(cfg["cost"].get("fallback_w_active", 70.0)))

    # difficulty labels (pass@k) and cheap features
    difficulty_counts = {}
    if not getattr(args, "no_difficulty", False):
        dl = cfg["baseline"].get("difficulty", {})
        diff = pass_at_k_labels(model, tok, problems, task, k=int(dl.get("k", 4)), temperature=float(dl.get("temperature", 0.7)), max_new_tokens=int(g["max_new_tokens"]), batch_size=int(g["batch_size"]), seed=int(cfg.get("seed", 0)))
        feats = cheap_features(problems, fp16, tok)
        diff.merge(feats, on="id").to_parquet(os.path.join(_cache_dir(), f"difficulty_{task}.parquet"), index=False)
        difficulty_counts = diff["stratum"].value_counts().to_dict()

    pmeta = _meta_frame(cfg, problems)
    acc = accuracy_table(fp16, pmeta, None, n_boot=int(cfg["metrics"]["bootstrap_resamples"]))
    cost = {"energy_j_per_problem": pw["energy_j"] / len(fp16), "wall_s": pw["wall_s"], "tokens_per_s": sum(r["n_gen"] for r in fp16) / max(1e-9, pw["wall_s"]), "mean_w": pw["mean_w"], "energy_source": pw["energy_source"], "simulated": False}
    metrics = {"accuracy": acc, "cost": cost, "latency_model": lm, "difficulty_counts": difficulty_counts, "n_heads_recorded": int(len(stats)), "acc_mean": acc["accuracy"]["mean"], "energy_j_per_problem": cost["energy_j_per_problem"]}
    meta["cell_name"] = "fp16"
    finish_entry(meta, metrics)
    print(json.dumps({k: v for k, v in metrics.items() if not isinstance(v, dict)}, indent=2))


def _prepare(base: Dict) -> Dict:
    base["logging"]["output_dir"] = results_root(base["logging"].get("output_dir", "results"))
    return base


def cmd_sweep(args):
    base = _prepare(load_yaml(args.config))
    key = "cells_minimum" if args.minimum and "cells_minimum" in base else ("cells" if "cells" in base and not args.minimum else None)
    cells = list(base[key]) if key else list(iter_cells(base, minimum=args.minimum))
    base.pop("cells", None); base.pop("cells_minimum", None)
    for cell in cells:
        cfg = resolve(base, cell)
        print(f"\n===== cell {cell_name(cell)}  hash {config_hash(cfg)} =====")
        run_cell(cfg, skip_existing=args.skip_existing)


def cmd_perhead(args):
    """I5: 50% single-head sparsification on every head of a 6-layer subset spanning low and high entropy."""
    from .interventions.sparsify import choose_layer_subset

    base = _prepare(load_yaml(args.config))
    stats_path = os.path.join(_cache_dir(), "head_stats.csv")
    stats = pd.read_csv(stats_path) if os.path.exists(stats_path) else pd.DataFrame()
    n_layers = int(base["model"].get("n_layers", 28))
    layers = base["perhead"].get("layers") or choose_layer_subset({i: r for i, r in stats.to_dict("index").items()}, n_layers, int(base["perhead"].get("n_layers", 6)))
    heads = base["perhead"].get("heads") or list(range(int(base["model"].get("n_heads", 12))))
    if args.minimum:
        heads = heads[: int(base["perhead"].get("heads_minimum", 4))]
    print("per-head sweep layers:", layers, "heads:", heads)
    for method in base["perhead"]["methods"]:
        for l in layers:
            for h in heads:
                cell = {"sparsifier": method, "keep_frac": float(base["perhead"].get("keep_frac", 0.5)), "layer": int(l), "head": int(h)}
                cfg = resolve(base, cell)
                print(f"\n===== cell {cell_name(cell)} =====")
                run_cell(cfg, skip_existing=args.skip_existing)


def cmd_frontier(args):
    """I8 energy repeats on the headline (measured) configs, then the I7 selector table from the
    deployment cells (I1-I4) with energies from analysis.figures.cell_energy."""
    from .analysis.figures import FRONTIER_EXPERIMENTS, cell_energy, load_all_metrics, load_repeats, reference_energy
    from .harness.power import median_with_spread

    base = _prepare(load_yaml(args.config))
    rr = results_root()
    reps = int(base["cost"].get("repeats", 3))
    rpath = os.path.join(_cache_dir(), "energy_repeats.json")
    out = json.load(open(rpath)) if os.path.exists(rpath) else {}
    for cell in base.get("headline_cells", []) if not args.selector_only else []:
        cfg = resolve(base, cell)
        es, srcs = [], []
        for r in range(reps):
            cfg_r = dict(cfg)
            cfg_r["_cell"] = {**cell, "repeat": r}
            m = run_cell(cfg_r, skip_existing=args.skip_existing)
            if m is None:  # skipped: read the finished repeat
                with open(os.path.join(run_dir(cfg_r), "metrics.json")) as f:
                    m = json.load(f)
            es.append(m["cost"]["measured_energy_j_per_problem"])
            srcs.append(m["cost"].get("energy_source"))
        out[cell_name(cell)] = {**median_with_spread(es), "values": es, "energy_source": srcs, "cell": cell}
        with open(rpath, "w") as f:
            json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))

    allm = load_all_metrics(rr)
    repeats = load_repeats(rr)
    e_ref = reference_energy(allm, repeats)
    task = base["task"]["dataset"]
    diff = pd.read_parquet(os.path.join(_cache_dir(), f"difficulty_{task}.parquet"))
    rows = []
    for exp in FRONTIER_EXPERIMENTS:
        for m in allm.get(exp, []):
            gpath = os.path.join(_cache_dir(), f"fp16_{task}.parquet") if exp.startswith("I1") else os.path.join(os.path.dirname(m["_path"]), "generations.parquet")
            if not os.path.exists(gpath) or "cost" not in m:
                continue
            gdf = pd.read_parquet(gpath)[["id", "correct", "n_gen"]]
            e_tok = cell_energy(m, repeats, e_ref) / max(1e-9, gdf["n_gen"].mean())
            name = "fp16" if exp.startswith("I1") else f"{exp}:{m['_meta'].get('cell_name', '')}"
            rows.append(gdf.assign(config=name, energy_j=gdf["n_gen"] * e_tok))
    if rows:
        table = pd.concat(rows).merge(diff[["id", "q_tokens", "n_numbers", "q_chars", "first_entropy"]], on="id", how="left")
        table.to_parquet(os.path.join(_cache_dir(), "selector_table.parquet"), index=False)
        print("selector table:", table["config"].nunique(), "configs x", table["id"].nunique(), "problems")


def cmd_analyze(args):
    from .analysis.figures import analyze

    analyze(args.results or results_root())


def cmd_gate(args):
    """Replication design §5.7: reference on the first N subset problems at the full token budget; go/no-go for a new model."""
    from .harness.gate import gate_verdict
    from .harness.generate import run_generation
    from .interventions.sparsify import SparseConfig, apply_sparse

    cfg = resolve(load_yaml(args.config), {})
    g = cfg["generation"]
    problems = _problems(cfg)[: int(args.n)]
    tok, model = _load_model(cfg)
    apply_sparse(model, SparseConfig(method="none"))
    recs = run_generation(model, tok, problems, cfg["task"]["dataset"], int(g["max_new_tokens"]), int(g["batch_size"]), topk=int(g.get("topk", 16)), desc="gate")
    v = gate_verdict(recs, int(g["max_new_tokens"]))
    v.update({"model": cfg["model"]["name"], "max_new_tokens": int(g["max_new_tokens"]), "examples": [r["text"][-300:] for r in recs[:3]]})
    with open(os.path.join(_cache_dir(), "gate.json"), "w") as f:
        json.dump(v, f, indent=2)
    print("GATE:", json.dumps({k: v[k] for k in ("model", "n", "accuracy", "nan_in_logprobs", "cap_frac", "runon_frac", "passed", "reasons")}, indent=2))
    if not v["passed"]:
        raise SystemExit(f"gate FAILED for {cfg['model']['name']}: {v['reasons']}; stop and report (no per-model harness patches)")
    return v


ANSWERDIV_EXPERIMENTS = ("I2_weight_sweep", "I3_kv_sweep", "I4_sparse_sweep", "I6_controls", "X1_tail8_gsm8k", "X1_tail8_arc", "R1_core")


def cmd_answerdiv(args):
    """Q15 / A10 (post hoc, secondary): answer-level divergence for every deployment cell, from cached generations.
    No GPU. Writes <results>/figures/answer_divergence.csv."""
    import glob

    from .metrics.divergence import answer_level_divergence

    root = args.results or results_root()
    refs, rows = {}, []
    for exp in ANSWERDIV_EXPERIMENTS:
        task = "arc" if exp == "I6_controls" or "arc" in exp else "gsm8k"
        for gpath in sorted(glob.glob(os.path.join(root, exp, "*", "generations.parquet"))):
            cell = os.path.basename(os.path.dirname(gpath))
            if cell in ("weight_bits16_kv_bits16", "single"):
                continue  # the reference itself
            if task not in refs:
                refs[task] = pd.read_parquet(os.path.join(root, "cache", f"fp16_{task}.parquet")).to_dict("records")
            out = answer_level_divergence(pd.read_parquet(gpath).to_dict("records"), refs[task], task=task)
            rows.append({"experiment": exp, "cell": cell, "task": task, **{k: v for k, v in out.items() if not isinstance(v, dict)},
                         **{f"{k}_{s}": v[s] for k, v in out.items() if isinstance(v, dict) for s in ("mean", "lo", "hi")}})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(root, "figures"), exist_ok=True)
    df.to_csv(os.path.join(root, "figures", "answer_divergence.csv"), index=False)
    cols = ["experiment", "cell", "n", "divergence_rate", "conversion_rate_mean", "conversion_rate_lo", "conversion_rate_hi", "n_benign", "n_harmful", "n_helpful", "n_wrong_to_wrong", "median_tdiv_benign", "median_tdiv_answer_changed"]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


def cmd_replication(args):
    """X2: cross-model table + figure from one results root per model (--root LABEL=PATH, repeatable)."""
    from .analysis.replication import write_replication

    roots = dict(r.split("=", 1) for r in args.root)
    print("wrote", write_replication(roots, args.out))


def cmd_latency(args):
    """Decode-latency micro-benchmark -> results/cache/latency_model.json (cost model for simulated cells)."""
    from .harness.latency_bench import run_bench
    from .harness.power import PowerMeter

    cfg = resolve(load_yaml(args.config), {})
    tok, model = _load_model(cfg)
    with PowerMeter(poll_hz=float(cfg["cost"]["poll_hz"]), fallback_w_active=float(cfg["cost"].get("fallback_w_active", 70.0))) as pm:
        fit = run_bench(model, watts=float(cfg["cost"].get("fallback_w_active", 70.0)))
    pw = pm.summary()
    if np.isfinite(pw["mean_w"]):
        fit["watts"] = pw["mean_w"]
    fit["power"] = pw
    with open(os.path.join(_cache_dir(), "latency_model.json"), "w") as f:
        json.dump(fit, f, indent=2)
    print(json.dumps({k: v for k, v in fit.items() if k != "points"}, indent=2))


def cmd_headstats(args):
    """Q12: per-head sink share and top-1% mass on the first N reference problems, plus each head's
    output-projection norm ||W_O[:, head]|| (Q4 covariate).  Merged into results/cache/head_stats.csv;
    I1's entropy and top-10% mass columns (which fixed the I5 layer subset) are left untouched."""
    from .harness.generate import run_generation
    from .interventions import sparsify as _sp
    from .interventions.sparsify import SparseConfig, apply_sparse
    from .metrics.entropy import stats_frame

    cfg = resolve(load_yaml(args.config), {})
    task = cfg["task"]["dataset"]
    problems = _problems(cfg)[: int(args.n)]
    tok, model = _load_model(cfg)
    g = cfg["generation"]
    apply_sparse(model, SparseConfig(method="none", record_entropy=True))
    run_generation(model, tok, problems, task, int(g["max_new_tokens"]), int(g["batch_size"]), topk=1, desc="head stats")
    new = stats_frame(_sp.SPARSE.summary())
    apply_sparse(model, SparseConfig(method="none"))
    hd = model.config.hidden_size // model.config.num_attention_heads
    wo = []
    for l, layer in enumerate(model.model.layers):
        W = layer.self_attn.o_proj.weight.detach().float()
        for h in range(model.config.num_attention_heads):
            wo.append({"layer": l, "head": h, "wo_norm": float(W[:, h * hd:(h + 1) * hd].norm())})
    new = new.merge(pd.DataFrame(wo), on=["layer", "head"], how="left")
    path = os.path.join(_cache_dir(), "head_stats.csv")
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    keep = ["layer", "head", "sink_share", "top1pct_mass", "wo_norm"]
    if not old.empty:
        old = old[[c for c in old.columns if c not in ("sink_share", "top1pct_mass", "wo_norm", "entropy_headstats_pass", "topk_mass_headstats_pass")]]
        merged = old.merge(new[keep + ["entropy", "topk_mass"]].rename(columns={"entropy": "entropy_headstats_pass", "topk_mass": "topk_mass_headstats_pass"}), on=["layer", "head"], how="left")
    else:
        merged = new
    merged.to_csv(path, index=False)
    print(merged.groupby("layer")[["entropy", "sink_share", "top1pct_mass", "wo_norm"]].mean().round(3).to_string())


def cmd_smoke(args):
    from .smoke import run_smoke

    run_smoke(args.model)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("make_subset", cmd_make_subset), ("baseline", cmd_baseline), ("control", cmd_control)):
        s = sub.add_parser(name); s.add_argument("--config", required=True); s.set_defaults(fn=fn)
        if name == "baseline":
            s.add_argument("--no-difficulty", action="store_true", help="skip pass@k difficulty labels (replication runs)")
            s.add_argument("--no-head-stats", action="store_true", help="skip head-statistic recording: a clean energy run")
    s = sub.add_parser("frontier"); s.add_argument("--config", required=True); s.add_argument("--skip-existing", action="store_true"); s.add_argument("--selector-only", action="store_true"); s.set_defaults(fn=cmd_frontier)
    for name, fn in (("sweep", cmd_sweep), ("perhead", cmd_perhead)):
        s = sub.add_parser(name); s.add_argument("--config", required=True); s.add_argument("--minimum", action="store_true"); s.add_argument("--skip-existing", action="store_true"); s.set_defaults(fn=fn)
    s = sub.add_parser("analyze"); s.add_argument("--results", default=None); s.set_defaults(fn=cmd_analyze)
    s = sub.add_parser("replication"); s.add_argument("--root", action="append", required=True); s.add_argument("--out", required=True); s.set_defaults(fn=cmd_replication)
    s = sub.add_parser("gate"); s.add_argument("--config", required=True); s.add_argument("--n", type=int, default=30); s.set_defaults(fn=cmd_gate)
    s = sub.add_parser("answerdiv"); s.add_argument("--results", default=None); s.set_defaults(fn=cmd_answerdiv)
    s = sub.add_parser("latency"); s.add_argument("--config", required=True); s.set_defaults(fn=cmd_latency)
    s = sub.add_parser("headstats"); s.add_argument("--config", required=True); s.add_argument("--n", type=int, default=100); s.set_defaults(fn=cmd_headstats)
    s = sub.add_parser("smoke"); s.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct"); s.set_defaults(fn=cmd_smoke)
    return p


def main(argv=None):
    hf_cache_dir()
    import_previous_results()
    args = build_parser().parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
