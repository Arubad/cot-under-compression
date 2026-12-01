"""Go/no-go gate for a new model (replication design §5.7), numpy only.

Run on the first 30 subset problems at the full 512-token budget before any replication cell. A model fails
if its accuracy is too low for churn statistics to mean anything, if fp32 logprobs contain NaN, or if its
output runs past the answer (hits the token cap, or writes new "Question:" blocks). The harness is not
patched per model: Qwen cannot be re-run under such patches, so a failing model is reported, not fixed.
"""
from __future__ import annotations

import re
from typing import Dict, List

import numpy as np

_ANSWER = re.compile(r"the answer is", re.IGNORECASE)


def has_run_on(text: str) -> bool:
    """True if a "Question:" appears after the first "The answer is" (markdown asterisks ignored)."""
    t = (text or "").replace("*", "")
    m = _ANSWER.search(t)
    return bool(m) and "Question:" in t[m.end():]


def gate_verdict(records: List[Dict], max_new_tokens: int, min_acc: float = 0.25, max_cap_frac: float = 0.10, max_runon_frac: float = 0.10) -> Dict:
    n = max(1, len(records))
    acc = sum(bool(r["correct"]) for r in records) / n
    cap = sum(int(r["n_gen"]) >= max_new_tokens for r in records) / n
    runon = sum(has_run_on(r.get("text", "")) for r in records) / n
    nan = any(np.isnan(np.asarray(r["topk_logprobs"], dtype=float)).any() for r in records if len(r.get("topk_logprobs", [])))
    reasons = []
    if acc < min_acc:
        reasons.append("accuracy")
    if nan:
        reasons.append("nan_in_logprobs")
    if cap > max_cap_frac:
        reasons.append("cap_frac")
    if runon > max_runon_frac:
        reasons.append("runon_frac")
    return {"n": len(records), "accuracy": acc, "nan_in_logprobs": bool(nan), "cap_frac": cap, "runon_frac": runon, "passed": not reasons, "reasons": reasons}
