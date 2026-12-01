"""Paper figures from the archived analysis CSVs (no GPU).

  .venv/bin/python paper/figures/make_figures.py

Fig. 1 (fig_churn.pdf): answer churn per model and compression cell. Bars above zero are answers that flip
wrong -> right, bars below zero flip right -> wrong; the diamond is the net change; the number on top is
every changed final answer, including wrong -> different-wrong. Data: A10 answer-level divergence
(Qwen: results/archive/analysis_2026-12-01; SmolLM2 / OLMo-2: each X2 root's figures/answer_divergence.csv).
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.dirname(os.path.abspath(__file__))

MODELS = [  # label, csv, {cell key: cell folder name}
    ("Qwen2.5-1.5B\n(GQA 6:1)", "results/archive/analysis_2026-12-01/answer_divergence.csv",
     {"kv8": "kv_bits8_kv_schemeper_token", "kv4": "kv_bits4_kv_schemeper_token", "nf4": "weight_bits4", "sw": "sparsifiersink_window_keep_frac0p5"}),
    ("SmolLM2-1.7B\n(MHA)", "results/archive/r1b_kaggle/cot/results_smollm2/figures/answer_divergence.csv",
     {"kv8": "kv_bits8", "kv4": "kv_bits4", "nf4": "weight_bits4", "sw": "sparsifiersink_window_keep_frac0p5"}),
    ("OLMo-2-1B\n(MHA, QK-norm)", "results/archive/r2_kaggle/cot/results_olmo2/figures/answer_divergence.csv",
     {"kv8": "kv_bits8", "kv4": "kv_bits4", "nf4": "weight_bits4", "sw": "sparsifiersink_window_keep_frac0p5"}),
]
CELLS = [("kv8", "INT8\nKV"), ("kv4", "INT4\nKV"), ("nf4", "NF4\nweights"), ("sw", "sink+win\n50 %")]

# reference palette (dataviz skill): diverging blue <-> red, validated light-mode pair; inks and chrome
HELP, HARM = "#257de0", "#ec4647"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def churn_rows():
    rows = []
    for label, csv, cells in MODELS:
        d = pd.read_csv(os.path.join(ROOT, csv))
        for key, _ in CELLS:
            r = d[d.cell == cells[key]].iloc[0]
            rows.append({"model": label, "cell": key, "helpful": int(r.n_helpful), "harmful": int(r.n_harmful),
                         "changed": int(r.n_harmful + r.n_helpful + r.n_wrong_to_wrong)})
    return pd.DataFrame(rows)


def fig_churn(df: pd.DataFrame) -> str:
    plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.05), sharey=True)
    x = range(len(CELLS))
    for ax, (label, _, _) in zip(axes, MODELS):
        m = df[df.model == label].set_index("cell").loc[[c for c, _ in CELLS]]
        ax.bar(x, m.helpful, width=0.62, color=HELP, label="wrong → right", zorder=2)
        ax.bar(x, -m.harmful, width=0.62, color=HARM, label="right → wrong", zorder=2)
        ax.scatter(x, m.helpful - m.harmful, marker="D", s=14, color=INK, zorder=3, label="net change")
        for xi, n in zip(x, m.changed):
            ax.text(xi, 64, f"{n}", ha="center", va="bottom", fontsize=6.5, color=INK2)
        ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
        ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.set_xticks(list(x), [c for _, c in CELLS])
        ax.tick_params(length=0)
        ax.set_title(label, fontsize=7.5, color=INK)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.set_ylim(-75, 75)
    axes[0].set_ylabel("answers flipped (of 300)")
    h, l = axes[0].get_legend_handles_labels()
    order = [l.index(k) for k in ("wrong → right", "right → wrong", "net change")]
    h, l = [h[i] for i in order], [l[i] for i in order]
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04), fontsize=7)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=0.4)
    out = os.path.join(OUT, "fig_churn.pdf")
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    df = churn_rows()
    df.to_csv(os.path.join(OUT, "fig_churn_data.csv"), index=False)
    print(df.to_string(index=False))
    print("wrote", fig_churn(df))
