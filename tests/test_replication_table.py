"""Cross-model replication table (plan Task 4) on synthetic results roots."""
import json
import math
import os

import pandas as pd
import pytest

from src.analysis.replication import replication_table, write_replication

QWEN_DIRS = {"kv8": ("I3_kv_sweep", "kv_bits8_kv_schemeper_token"), "kv4": ("I3_kv_sweep", "kv_bits4_kv_schemeper_token"),
             "nf4": ("I2_weight_sweep", "weight_bits4"), "sink_window50": ("I4_sparse_sweep", "sparsifiersink_window_keep_frac0p5")}
R1_DIRS = {"kv8": ("R1_core", "kv_bits8"), "kv4": ("R1_core", "kv_bits4"), "nf4": ("R1_core", "weight_bits4"),
           "sink_window50": ("R1_core", "sparsifiersink_window_keep_frac0p5")}

REF = [("p0", "5", True), ("p1", "6", True), ("p2", "7", True), ("p3", "8", False)]  # reference accuracy 0.75
# per cell: (diverged ids, {id: (pred, correct)} for changed answers)
CELLS = {
    "kv8": (["p0"], {}),
    "kv4": (["p0", "p1", "p2", "p3"], {"p0": ("9", False), "p3": ("1", False)}),  # 1 harmful + 1 wrong->wrong: acc 0.5
    "nf4": (["p0", "p1"], {"p1": ("2", False)}),
    "sink_window50": (["p1", "p2"], {}),
}


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f)


def make_root(base, layout, repeats=False):
    os.makedirs(os.path.join(base, "cache"), exist_ok=True)
    pd.DataFrame([{"id": i, "gen_tokens": [1, 2, 3], "pred": p, "correct": c} for i, p, c in REF]).to_parquet(os.path.join(base, "cache", "fp16_gsm8k.parquet"))
    _write_json(os.path.join(base, "I1_baseline", "single", "metrics.json"), {"acc_mean": 0.75, "cost": {"energy_j_per_problem": 200.0, "simulated": False}})
    if repeats:
        _write_json(os.path.join(base, "cache", "energy_repeats.json"), {"weight_bits16_kv_bits16": {"median": 224.0}, "weight_bits4_kv_bits16": {"median": 258.0}})
    for cell, (div, changed) in CELLS.items():
        exp, d = layout[cell]
        rows = []
        for i, p, c in REF:
            p2, c2 = changed.get(i, (p, c))
            rows.append({"id": i, "gen_tokens": [9, 2, 3] if i in div else [1, 2, 3], "pred": p2, "correct": c2})
        acc = sum(r["correct"] for r in rows) / 4
        sim = cell != "nf4"
        cost = {"ratio_bandwidth": 0.9, "energy_j_per_problem": 180.0, "simulated": True} if sim else {"measured_energy_j_per_problem": 300.0, "energy_j_per_problem": 300.0, "simulated": False}
        _write_json(os.path.join(base, exp, d, "metrics.json"), {"acc_mean": acc, "accuracy": {"gap_to_fp16": {"mean": 0.75 - acc, "lo": 0.0, "hi": 0.5}},
                                                              "divergence": {"km_median_first_divergence": {"mean": 4.0}}, "cost": cost, "simulated_energy": sim})
        pd.DataFrame(rows).to_parquet(os.path.join(base, exp, d, "generations.parquet"))
    return str(base)


@pytest.fixture
def roots(tmp_path):
    return {"qwen2.5-1.5b": make_root(tmp_path / "qwen", QWEN_DIRS, repeats=True), "smollm2-1.7b": make_root(tmp_path / "smol", R1_DIRS)}


def _row(df, model, cell):
    r = df[(df.model == model) & (df.cell == cell)]
    assert len(r) == 1
    return r.iloc[0]


def test_replication_table_values(roots):
    df = replication_table(roots)
    kv4 = _row(df, "smollm2-1.7b", "kv4")
    assert kv4.ref_acc == 0.75 and kv4.acc == 0.5 and math.isclose(kv4.rel_gap, 0.25 / 0.75)
    assert kv4.conversion_rate == 0.5 and kv4.n_changed == 2 and kv4.divergence_rate == 1.0
    assert _row(df, "smollm2-1.7b", "sink_window50").conversion_rate == 0.0
    assert kv4.excess_conversion == 0.5
    assert math.isnan(_row(df, "smollm2-1.7b", "kv8").excess_conversion)
    assert kv4.kv_sharing == 1.0 and _row(df, "qwen2.5-1.5b", "kv4").kv_sharing == 6.0
    assert _row(df, "qwen2.5-1.5b", "kv4").acc == 0.5  # Qwen read from the I-series paths


def test_replication_energy_prefers_repeats(roots):
    df = replication_table(roots)
    assert math.isclose(_row(df, "qwen2.5-1.5b", "nf4").energy_ratio, 258 / 224)
    assert math.isclose(_row(df, "smollm2-1.7b", "nf4").energy_ratio, 300 / 200)
    kv4 = _row(df, "smollm2-1.7b", "kv4")
    assert kv4.energy_ratio == 0.9 and bool(kv4.energy_measured) is False  # simulated: the cost-model ratio


def test_replication_table_missing_cell(roots):
    import shutil

    shutil.rmtree(os.path.join(roots["smollm2-1.7b"], "R1_core", "weight_bits4"))
    nf4 = _row(replication_table(roots), "smollm2-1.7b", "nf4")
    assert math.isnan(nf4.acc)


def test_write_replication_outputs(roots, tmp_path):
    csv = write_replication(roots, str(tmp_path / "out"))
    assert os.path.exists(csv) and os.path.exists(os.path.join(tmp_path / "out", "fig_replication.png"))
    assert len(pd.read_csv(csv)) == 8


def test_replication_command(roots, tmp_path):
    from src.run import build_parser

    out = str(tmp_path / "cli")
    a = build_parser().parse_args(["replication", "--root", f"qwen2.5-1.5b={roots['qwen2.5-1.5b']}", "--root", f"smollm2-1.7b={roots['smollm2-1.7b']}", "--out", out])
    a.fn(a)
    assert len(pd.read_csv(os.path.join(out, "replication_table.csv"))) == 8
