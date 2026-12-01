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
