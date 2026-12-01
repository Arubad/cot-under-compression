# Workshop paper (draft)

`main.tex` + `refs.bib` → `main.pdf` (4 pages + references). Build: `tectonic -X compile main.tex` (run from `paper/`).
Figure 1: `.venv/bin/python paper/figures/make_figures.py` (reads the archived answer-divergence CSVs; writes `figures/fig_churn.{pdf,png}` and the plotted numbers to `figures/fig_churn_data.csv`).

One-page summaries for IISc: `onepagers/sen.tex` (frontier, selector, answer churn) and `onepagers/simmhan.tex` (step model, roofline, measured vs modelled energy); build each with `tectonic -X compile <name>.tex` from `onepagers/`. The cross-model latency numbers are in `research/experiments/DIAG_latency_kv.md` §C.

Every number traces to: `results/archive/analysis_2026-11-30/` (registered H1–H3, frontier), `analysis_2026-12-01/answer_divergence.csv` (Qwen A10), `analysis_replication/replication_table.csv` (X2), `research/experiments/{X1,X2,DIAG_*}.md`. Reporting choices follow D-009 (Q15–Q17).

Before submission:
- [ ] Pick the venue and move to its style file (layout here imitates a 5.5 in single-column workshop page).
- [x] Bib verified against the arXiv API (2026-12-01): all 19 ids, titles, authors and years; the claim cited for each recent paper checked against its abstract (Liu et al. now cited as the counter-finding on CoT length; Arya and Simmhan moved to the NF4 energy sentence).
- [ ] Decide whether "Compute" stays as written once de-anonymised; add the code URL to "Reproducibility".
- [ ] Optional: the SmolLM2 latency rerun (~10 min) to fill its simulated-energy gap.
