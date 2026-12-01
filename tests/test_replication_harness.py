"""Harness pieces for the two-model replication (docs/superpowers/specs/2026-12-01-multimodel-replication-design.md)."""
import pytest

from src.run import build_parser, check_reference_model

SMOL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
OLMO = "allenai/OLMo-2-0425-1B-Instruct"


def test_baseline_flags_parse():
    a = build_parser().parse_args(["baseline", "--config", "c.yaml", "--no-difficulty", "--no-head-stats"])
    assert a.no_difficulty is True and a.no_head_stats is True
    b = build_parser().parse_args(["baseline", "--config", "c.yaml"])
    assert b.no_difficulty is False and b.no_head_stats is False


def test_reference_model_guard_mismatch(tmp_path):
    (tmp_path / "reference_model.txt").write_text(OLMO + "\n")
    with pytest.raises(RuntimeError) as e:
        check_reference_model(str(tmp_path), SMOL)
    assert OLMO in str(e.value) and SMOL in str(e.value)


QWEN = "Qwen/Qwen2.5-1.5B-Instruct"


def test_reference_model_guard_match(tmp_path):
    (tmp_path / "reference_model.txt").write_text(SMOL)
    check_reference_model(str(tmp_path), SMOL)


def test_reference_model_guard_missing_file_means_qwen(tmp_path):
    """Final review, Important 1: a cache without reference_model.txt predates the file, so it is Qwen's.
    A non-Qwen cell run with RESULTS_ROOT unset must stop, not score against Qwen's reference."""
    (tmp_path / "fp16_gsm8k.parquet").write_bytes(b"")  # a legacy cache: reference present, no model file
    check_reference_model(str(tmp_path), QWEN)
    with pytest.raises(RuntimeError) as e:
        check_reference_model(str(tmp_path), OLMO)
    assert QWEN in str(e.value) and OLMO in str(e.value)


def test_reference_model_guard_empty_cache(tmp_path):
    """No reference built yet (first cell or a smoke run of another model): nothing to protect."""
    check_reference_model(str(tmp_path), OLMO)


def test_write_reference_records_the_model(tmp_path, monkeypatch):
    """Every path that builds a reference cache (baseline, run_cell's first reference) records its model."""
    import pandas as pd

    from src.run import write_reference

    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path))
    write_reference([{"id": "p0", "pred": "5", "correct": True}], "gsm8k", OLMO)
    assert (tmp_path / "cache" / "reference_model.txt").read_text().strip() == OLMO
    assert len(pd.read_parquet(tmp_path / "cache" / "fp16_gsm8k.parquet")) == 1
    check_reference_model(str(tmp_path / "cache"), OLMO)


# ---------------------------------------------------------------- Task 2: the 512-token gate run
from src.harness.gate import gate_verdict, has_run_on  # noqa: E402


def test_run_on_detects_new_question():
    assert has_run_on("2+2=4. The answer is 4.\n\nQuestion: A farmer ...") is True


def test_run_on_markdown_and_clean():
    assert has_run_on("so **The answer is 18.**") is False
    assert has_run_on("**The answer is 18.** Question: next") is True


def _r(correct, n_gen=100, text="The answer is 3.", lp=None):
    return {"correct": correct, "n_gen": n_gen, "text": text, "topk_logprobs": lp if lp is not None else [[-0.1, -2.0]]}


def test_gate_verdict_thresholds():
    recs = [_r(True)] * 3 + [_r(False, n_gen=512)] + [_r(False)] * 6
    v = gate_verdict(recs, max_new_tokens=512)
    assert v["accuracy"] == 0.3 and v["cap_frac"] == 0.1 and v["runon_frac"] == 0.0
    assert v["nan_in_logprobs"] is False and v["passed"] is True and v["reasons"] == []


def test_gate_verdict_fails_each_reason():
    low = gate_verdict([_r(True)] * 2 + [_r(False)] * 8, 512)
    assert "accuracy" in low["reasons"] and low["passed"] is False
    cap = gate_verdict([_r(True)] * 3 + [_r(True, n_gen=512)] * 2 + [_r(False)] * 5, 512)
    assert "cap_frac" in cap["reasons"] and cap["passed"] is False
    nan = gate_verdict([_r(True, lp=[[float("nan"), -1.0]])] + [_r(True)] * 9, 512)
    assert "nan_in_logprobs" in nan["reasons"] and nan["passed"] is False
    runon = gate_verdict([_r(True, text="The answer is 3. Question: x")] * 2 + [_r(True)] * 8, 512)
    assert "runon_frac" in runon["reasons"] and runon["passed"] is False


def test_gate_command_registered():
    a = build_parser().parse_args(["gate", "--config", "c.yaml"])
    assert a.n == 30 and a.fn.__name__ == "cmd_gate"


# ---------------------------------------------------------------- Task 3: model configs (frozen settings identical to Qwen's)
from src.common.config import cell_name, load_yaml, resolve  # noqa: E402

MODELS = {
    "smollm2": ("configs/models/smollm2_1p7b.yaml", "configs/replication_smollm2.yaml", SMOL, 24, 32),
    "olmo2": ("configs/models/olmo2_1b.yaml", "configs/replication_olmo2.yaml", OLMO, 16, 16),
}
# SmolLM2 OOMs at batch 8 in the custom attention path (r1, 2026-12-01: 32 heads, MHA KV); plan Task 7 recovery
BATCH = {SMOL: 4, OLMO: 8}
CELL_DIRS = ["kv_bits8", "kv_bits4", "weight_bits4", "sparsifiersink_window_keep_frac0p5"]


def _frozen(c, name, n_layers, n_heads):
    assert c["model"]["name"] == name and c["model"]["n_layers"] == n_layers and c["model"]["n_heads"] == n_heads
    assert c["model"]["dtype"] == "float32" and c["model"]["attn_implementation"] == "eager"
    assert c["generation"]["max_new_tokens"] == 512 and c["generation"]["batch_size"] == BATCH[name] and c["generation"]["topk"] == 16
    assert c["task"]["dataset"] == "gsm8k" and c["task"]["subset"] == "configs/gsm8k_300_stratified.json"
    i = c["intervention"]
    assert i["kv_scheme"] == "per_token" and i["kv_residual_tokens"] == 64 and i["weight_compute_dtype"] == "float32" and i["sparse_sink_tokens"] == 4


@pytest.mark.parametrize("key", sorted(MODELS))
def test_replication_configs_frozen_settings(key):
    base_path, rep_path, name, n_layers, n_heads = MODELS[key]
    base = resolve(load_yaml(base_path), {})
    _frozen(base, name, n_layers, n_heads)
    assert base["experiment_id"] == "I1_baseline"
    rep = load_yaml(rep_path)
    cells = rep.pop("cells_minimum")
    assert rep["experiment_id"] == "R1_core"
    assert [cell_name(c) for c in cells] == CELL_DIRS
    for c in cells:
        _frozen(resolve(rep, c), name, n_layers, n_heads)
    assert resolve(rep, cells[3])["intervention"]["sparsifier"] == "sink_window" and resolve(rep, cells[3])["intervention"]["keep_frac"] == 0.5


def test_answerdiv_reads_replication_cells():
    from src.run import ANSWERDIV_EXPERIMENTS
    assert "R1_core" in ANSWERDIV_EXPERIMENTS
