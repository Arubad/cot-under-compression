"""Answer-level divergence (Q15, amendment A10): does a trajectory divergence change the final answer?"""
from src.metrics.divergence import answer_level_divergence


def _rec(i, toks, pred, correct):
    return {"id": f"p{i}", "gen_tokens": toks, "pred": pred, "correct": correct}


def test_categories_and_rates():
    ref = [
        _rec(0, [1, 2, 3], "5", True),    # identical trajectory
        _rec(1, [1, 2, 3], "5", True),    # diverges, same answer (benign)
        _rec(2, [1, 2, 3], "5", True),    # diverges, correct -> wrong (harmful)
        _rec(3, [1, 2, 3], "7", False),   # diverges, wrong -> correct (helpful)
        _rec(4, [1, 2, 3], "7", False),   # diverges, wrong -> different wrong
    ]
    cfg = [
        _rec(0, [1, 2, 3], "5", True),
        _rec(1, [1, 9, 3], "5.0", True),  # numerically the same answer
        _rec(2, [9, 2, 3], "6", False),
        _rec(3, [1, 2, 9, 9], "5", True),
        _rec(4, [1, 9], "8", False),
    ]
    out = answer_level_divergence(cfg, ref, task="gsm8k", n_boot=200)
    assert out["n"] == 5
    assert out["n_diverged"] == 4
    assert out["n_benign"] == 1
    assert out["n_harmful"] == 1 and out["n_helpful"] == 1 and out["n_wrong_to_wrong"] == 1
    assert abs(out["conversion_rate"]["mean"] - 3 / 4) < 1e-9          # answer changed | diverged
    assert abs(out["harmful_rate"]["mean"] - 1 / 4) < 1e-9             # correct -> wrong | diverged
    # net accuracy change from the categories equals the plain accuracy difference
    assert out["net_accuracy_change"] == 0.0
    # median first-divergence token, split by outcome
    assert out["median_tdiv_benign"] == 1.0
    assert out["median_tdiv_answer_changed"] == 1.0


def test_missing_reference_rows_are_skipped_and_none_preds_match():
    ref = [_rec(0, [1, 2], None, False)]
    cfg = [_rec(0, [1, 3], None, False), _rec(1, [1], "3", True)]
    out = answer_level_divergence(cfg, ref, task="gsm8k", n_boot=50)
    assert out["n"] == 1 and out["n_diverged"] == 1 and out["n_benign"] == 1
