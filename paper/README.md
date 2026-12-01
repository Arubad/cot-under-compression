# Workshop paper (draft)

`main.tex` + `refs.bib` → `main.pdf` (4 pages + references). Build: `tectonic -X compile main.tex` (run from `paper/`).
Figure 1: `.venv/bin/python paper/figures/make_figures.py` (reads the archived answer-divergence CSVs; writes `figures/fig_churn.{pdf,png}` and the plotted numbers to `figures/fig_churn_data.csv`).

Every number traces to: `results/archive/analysis_2026-11-30/` (registered H1–H3, frontier), `analysis_2026-12-01/answer_divergence.csv` (Qwen A10), `analysis_replication/replication_table.csv` (X2), `research/experiments/{X1,X2,DIAG_*}.md`. Reporting choices follow D-009 (Q15–Q17).

Before submission:
- [ ] Pick the venue and move to its style file (layout here imitates a 5.5 in single-column workshop page).
- [ ] Verify the bib entries marked `% VERIFY` (author lists for PM-KVQ, KVarN, The Quantization Trap, Lian et al., Lotfi et al., Liu et al., Arya and Simmhan).
- [ ] Decide whether "Compute" stays as written once de-anonymised; add the code URL to "Reproducibility".
- [ ] Optional: the SmolLM2 latency rerun (~10 min) to fill its simulated-energy gap.
