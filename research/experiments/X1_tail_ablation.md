# X1 — tail ablation: exposure vs recent-key precision (exploratory)

**Status:** 🔒 prediction frozen 2026-12-01, before launch · ✅ run 2026-12-01 (q5, Kaggle T4, `62d3c3c`) · the exposure reading wins; my expectation (recent-key) was wrong
**Hypothesis served:** none registered. Exploratory and post hoc: it follows up the I6 confound and DIAG B, so it is labelled exploratory in the write-up and is not part of the H1–H3 tests.

## 1. Question
I6 found that INT4 per-token KV costs 12.3 pt on GSM8K and nothing on ARC. With a 64-token full-precision tail, every ARC answer position and the end of the question stay unquantised, so that contrast fits two explanations:
- **Exposure:** KV damage needs a long chain to act on.
- **Recent-key precision (DIAG B):** KV damage comes from quantising the most recent keys, which the 64-token tail protects on short answers.

Shrinking the tail to 8 tokens quantises the question and options during ARC decoding, which separates the two.

## 2. Prediction (frozen 2026-12-01, before launch)
Cells: INT4 per-token KV, 8-token tail, on GSM8K-300 (stratified subset) and ARC-Challenge test 0–199. References: the cached I1 (GSM8K, 64.7 %) and I6 (ARC, 76.5 %) runs. The commit, stack and control gate are the same as in q4.
- **GSM8K, tail 8:** larger loss than with the 64-token tail (12.3 pt). Predicted gap 15–40 pt, KM median first divergence ≤ 8 tokens.
- **ARC, tail 8:** the two readings disagree here.
  - *Recent-key* predicts an ARC gap **≥ 5 pt**.
  - *Exposure* predicts an ARC gap **≤ max(1 pt, ⅓ × the GSM8K tail-8 gap)**, the same rule as I6.
  - My expectation, from DIAG B: the recent-key reading wins, with an ARC gap of 5–20 pt.
- A result between the two thresholds is **inconclusive** at n = 200 (CI about ±4 pt).

## 3. Design
`sweep --config configs/tail8_gsm8k.yaml --minimum` and `sweep --config configs/tail8_arc.yaml --minimum`, after the zero-change control. Experiment IDs `X1_tail8_gsm8k` and `X1_tail8_arc`, which the pre-registered analysis does not read. Estimated GPU time: control 0.25 h, GSM8K cell ~0.35 h, ARC cell ~0.1 h. Run on Kaggle T4 (D-007).

## 4. Result (2026-12-01; q5 on Kaggle T4 at `62d3c3c`; control bit-exact against the I1 cache, 0/50)
| Cell | Accuracy | Gap to reference | KM median T_div | Diverged | Answer changed \| diverged | Correct→wrong / wrong→correct |
|---|---|---|---|---|---|---|
| GSM8K INT4, tail 64 (I3) | 52.3 % | 12.3 pt [6.3, 17.7] | 8 | 98 % | 0.50 | 59 / 22 |
| **GSM8K INT4, tail 8** | **41.7 %** | **23.0 pt** [17.7, 28.3] | **7** [6, 8] | 99 % | 0.54 | 79 / 10 |
| ARC INT4, tail 64 (I6) | 78.0 % | −1.5 pt [−4.0, 1.0] | 16 | 22 % | 0.26 | 2 / 5 |
| **ARC INT4, tail 8** | **75.5 %** | **1.0 pt** [−3.0, 5.0] | **8** [8, 11], 55 % censored | 45 % | 0.21 | 9 / 7 |

| Prediction | Observed | |
|---|---|---|
| GSM8K tail-8 gap 15–40 pt, KM ≤ 8 | 23.0 pt, KM 7 | ✅ |
| Recent-key reading: ARC gap ≥ 5 pt | 1.0 pt (CI upper bound 5.0) | ❌ |
| Exposure reading: ARC gap ≤ max(1, ⅓ × 23.0) = 7.7 pt | 1.0 pt | ✅ |
| My expectation: ARC gap 5–20 pt | 1.0 pt | ❌ |

## 5. Interpretation
- **Recent-key precision matters for long chains.** Shrinking the tail from 64 to 8 roughly doubles the GSM8K loss (12.3 → 23.0 pt). Almost all of the extra loss is one-sided: 79 correct→wrong against 10 wrong→correct.
- **Short answers tolerate quantised question keys.** With an 8-token tail, ARC's question and options are quantised for most of the answer. Trajectories leave the reference twice as often (45 % against 22 %), but answers barely change (net 1.0 pt, inside noise). So the I6 null was **not** just the 64-token tail protecting ARC, and the exposure reading survives the test meant to break it.
- **Caveat: this does not isolate chain length.** ARC differs from GSM8K in task type as well as length: multiple choice with a one-letter answer, against exact multi-step arithmetic. And within GSM8K, the H1 tertile analysis found the damage flat in chain length. The careful claim is: *INT4-KV damage needs an extended generation to act on, and how much it does depends on how many recent keys stay in full precision. Within the GSM8K range of chain lengths, longer chains don't add damage.*
- **Divergence without damage, again.** ARC tail 8 doubles the divergence rate at no accuracy cost, the fourth such case (with NF4, sink + window and ARC tail 64).

## 6. Next
- Paper: report X1 as exploratory, next to I6, with the task-type caveat.
- A cleaner length test (same task, controlled chain length) fits the planned synthetic lab-model project better than this study.
