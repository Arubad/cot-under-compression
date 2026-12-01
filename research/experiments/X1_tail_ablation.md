# X1 — tail ablation: exposure vs recent-key precision (exploratory)

**Status:** 🔒 prediction frozen 2026-12-01, before launch · ⬜ not run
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

## 4–6. Result / Interpretation / Next
_(after run)_
