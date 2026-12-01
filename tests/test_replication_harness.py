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


def test_reference_model_guard_match_and_missing(tmp_path):
    check_reference_model(str(tmp_path), SMOL)  # no file (Qwen's cache predates it): no error
    (tmp_path / "reference_model.txt").write_text(SMOL)
    check_reference_model(str(tmp_path), SMOL)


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
