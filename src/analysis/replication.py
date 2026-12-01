"""Cross-model replication table and figure (X2; docs/superpowers/specs/2026-12-01-multimodel-replication-design.md).

Reads one results root per model. Qwen's cells live under the I-series experiment IDs; the replication
models' cells under R1_core. Energy is only ever a within-model ratio (anti-goal: never pooled).
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..metrics.divergence import answer_level_divergence

CELL_PATHS: Dict[str, List[Tuple[str, str]]] = {
    "kv8": [("I3_kv_sweep", "kv_bits8_kv_schemeper_token"), ("R1_core", "kv_bits8")],
    "kv4": [("I3_kv_sweep", "kv_bits4_kv_schemeper_token"), ("R1_core", "kv_bits4")],
    "nf4": [("I2_weight_sweep", "weight_bits4"), ("R1_core", "weight_bits4")],
    "sink_window50": [("I4_sparse_sweep", "sparsifiersink_window_keep_frac0p5"), ("R1_core", "sparsifiersink_window_keep_frac0p5")],
}
# label -> (hf name, query heads, KV heads, head_dim)
MODEL_INFO: Dict[str, Tuple[str, int, int, int]] = {
    "qwen2.5-1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", 12, 2, 128),
    "smollm2-1.7b": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", 32, 32, 64),
    "olmo2-1b": ("allenai/OLMo-2-0425-1B-Instruct", 16, 16, 128),
}
NAN = float("nan")


def _load(path: str) -> Optional[Dict]:
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _repeat_median(root: str, prefix: str) -> Optional[float]:
    reps = _load(os.path.join(root, "cache", "energy_repeats.json")) or {}
    for k, v in reps.items():
        if k.startswith(prefix):
            return float(v["median"])
    return None


def _reference_energy(root: str) -> float:
    rep = _repeat_median(root, "weight_bits16_kv_bits16")
    if rep is not None:
        return rep
    m = _load(os.path.join(root, "I1_baseline", "single", "metrics.json")) or {}
    c = m.get("cost", {})
    return float(c.get("measured_energy_j_per_problem", c.get("energy_j_per_problem", NAN)))


def _cell_row(root: str, cell: str, ref_acc: float, ref_records: List[Dict], e_ref: float) -> Dict:
    for exp, d in CELL_PATHS[cell]:
        mp = os.path.join(root, exp, d, "metrics.json")
        if os.path.exists(mp):
            break
    else:
        return {"acc": NAN}
    m = _load(mp)
    gap = m.get("accuracy", {}).get("gap_to_fp16", {})
    row = {"acc": float(m["acc_mean"]), "gap": float(gap.get("mean", NAN)), "gap_lo": float(gap.get("lo", NAN)), "gap_hi": float(gap.get("hi", NAN)),
           "km_median": float(m.get("divergence", {}).get("km_median_first_divergence", {}).get("mean", NAN))}
    row["rel_gap"] = row["gap"] / ref_acc if ref_acc else NAN
    cost = m.get("cost", {})
    if cost.get("simulated", m.get("simulated_energy", False)):
        row["energy_ratio"], row["energy_measured"] = float(cost.get("ratio_bandwidth", NAN)), False
    else:
        e = _repeat_median(root, "weight_bits4_kv_bits16") if cell == "nf4" else None
        e = e if e is not None else float(cost.get("measured_energy_j_per_problem", cost.get("energy_j_per_problem", NAN)))
        row["energy_ratio"], row["energy_measured"] = e / e_ref, True
    gp = os.path.join(os.path.dirname(mp), "generations.parquet")
    if os.path.exists(gp):
        a = answer_level_divergence(pd.read_parquet(gp).to_dict("records"), ref_records, task="gsm8k", n_boot=200)
        row.update({"divergence_rate": a["divergence_rate"], "conversion_rate": a["conversion_rate"]["mean"],
                    "n_changed": a["n_harmful"] + a["n_helpful"] + a["n_wrong_to_wrong"], "net_change": a["net_accuracy_change"]})
    return row


def replication_table(roots: Dict[str, str]) -> pd.DataFrame:
    rows = []
    for label, root in roots.items():
        _, q, kv, hd = MODEL_INFO.get(label, ("", 0, 0, 0))
        base = _load(os.path.join(root, "I1_baseline", "single", "metrics.json")) or {}
        ref_acc = float(base.get("acc_mean", NAN))
        ref_records = pd.read_parquet(os.path.join(root, "cache", "fp16_gsm8k.parquet")).to_dict("records")
        e_ref = _reference_energy(root)
        for cell in CELL_PATHS:
            r = {"model": label, "cell": cell, "kv_sharing": q / kv if kv else NAN, "head_dim": hd or NAN, "ref_acc": ref_acc}
            r.update(_cell_row(root, cell, ref_acc, ref_records, e_ref))
            rows.append(r)
    cols = ["model", "cell", "kv_sharing", "head_dim", "ref_acc", "acc", "gap", "gap_lo", "gap_hi", "rel_gap", "km_median", "divergence_rate",
            "conversion_rate", "n_changed", "net_change", "energy_ratio", "energy_measured"]
    df = pd.DataFrame(rows).reindex(columns=cols)
    df["excess_conversion"] = NAN
    for label in roots:
        conv = df[df.model == label].set_index("cell")["conversion_rate"]
        df.loc[(df.model == label) & (df.cell == "kv4"), "excess_conversion"] = conv.get("kv4", NAN) - conv.get("sink_window50", NAN)
    return df


def write_replication(roots: Dict[str, str], out_dir: str) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    df = replication_table(roots)
    csv = os.path.join(out_dir, "replication_table.csv")
    df.to_csv(csv, index=False)
    labels = list(roots)
    ticks = [f"{m}\n{df[df.model == m].kv_sharing.iloc[0]:g}:1 KV sharing" for m in labels]
    x = np.arange(len(labels))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
    for k, (cell, name) in enumerate((("kv4", "INT4 KV"), ("nf4", "NF4 weights"))):
        v = [df[(df.model == m) & (df.cell == cell)].rel_gap.iloc[0] for m in labels]
        a1.bar(x + (k - 0.5) * 0.38, v, 0.38, label=name)
    a1.set_xticks(x, ticks, fontsize=8); a1.set_ylabel("accuracy gap / reference accuracy"); a1.legend(fontsize=8); a1.axhline(0, color="0.5", lw=0.8)
    a2.bar(x, [df[(df.model == m) & (df.cell == "kv4")].excess_conversion.iloc[0] for m in labels], 0.5, color="C3")
    a2.set_xticks(x, ticks, fontsize=8); a2.set_ylabel("P(answer changes | diverged):\nINT4 KV minus sink+window"); a2.axhline(0, color="0.5", lw=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_replication.png"), dpi=150)
    plt.close(fig)
    return csv
