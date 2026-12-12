"""English figures and tables for the journal article (docs/paper/).

    python -m scripts.paper_figures
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.make_figures import aggregate_ft

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "docs" / "paper" / "img"

C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SETS = [("ru_synth", "RU-Synth (n=420)", C1), ("ru_natural", "RU-Natural (n=50)", C2), ("kk_pilot", "KK-Pilot (n=30)", C3)]
NAMES = {"tfidf_word": "TF-IDF (word forms)", "tfidf_lemma": "TF-IDF (lemmas)", "tfidf_char": "TF-IDF (char 2–4)"}

plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})


def name(base, k):
    return NAMES.get(k, base[k]["name"])


def fig_case_acc(base):
    keys = list(base)
    y, h = np.arange(len(keys)), 0.26
    fig, ax = plt.subplots(figsize=(6.3, 4.6))
    for j, (s, label, col) in enumerate(SETS):
        v = [base[k][s]["case_acc"] if s in base[k] else np.nan for k in keys]
        lo = [base[k][s]["case_acc"] - base[k][s]["case_acc_lo"] if s in base[k] else 0 for k in keys]
        hi = [base[k][s]["case_acc_hi"] - base[k][s]["case_acc"] if s in base[k] else 0 for k in keys]
        pos = y + (j - 1) * h
        ax.barh(pos, v, height=h - 0.04, color=col, label=label)
        ax.errorbar(v, pos, xerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=0.8, capsize=1.5)
    ax.axvline(0.5, color=INK2, ls="--", lw=1)
    ax.set_yticks(y, [name(base, k) for k in keys])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Case accuracy: share of items with cos(O, P) > cos(O, C); dashed line = chance")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.grid(axis="x", color=GRID, lw=0.7); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(OUT / "fig2_case_accuracy.png", dpi=300); plt.close(fig)


def fig_sims(base, s="ru_natural"):
    keys = [k for k in base if s in base[k] and not k.startswith("tfidf")]
    y = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(6.3, 2.9))
    for i, k in enumerate(keys):
        r = base[k][s]; vals = [r["sim_OP"], r["sim_OC"], r["sim_OS"]]
        ax.plot([min(vals), max(vals)], [i, i], color=GRID, lw=2, zorder=1)
    for f, label, col in (("sim_OP", "cos(O, P): same meaning, different order", C1),
                          ("sim_OC", "cos(O, C): reversed meaning, same lemma order", C2),
                          ("sim_OS", "cos(O, S): reversed meaning, roles swapped", C3)):
        ax.scatter([base[k][s][f] for k in keys], y, s=36, color=col, label=label, zorder=3, edgecolor="white", lw=1)
    ax.set_yticks(y, [name(base, k) for k in keys]); ax.invert_yaxis()
    ax.set_xlabel("Mean cosine similarity to the original sentence O (RU-Natural)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=1, frameon=False, fontsize=8)
    ax.grid(axis="x", color=GRID, lw=0.7); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(OUT / "fig3_similarities.png", dpi=300); plt.close(fig)


def fig_finetune(base, agg, model="multi-MiniLM-L12"):
    names = {"base": "Original", "case": "+ case\nnegatives", "hnp": "+ RuHNP\n(control)", "case+hnp": "+ case\n+ RuHNP"}
    configs = ["base"] + [c for c in ("case", "hnp", "case+hnp") if (model, c) in agg]
    x, w = np.arange(len(configs)), 0.26
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.9), gridspec_kw={"width_ratios": [2.2, 1]})
    for j, (s, label, col) in enumerate(SETS):
        mu = [base[model][s]["case_acc"] if c == "base" else agg[(model, c)][f"{s}.case_acc"][0] for c in configs]
        sd = [0 if c == "base" else agg[(model, c)][f"{s}.case_acc"][1] for c in configs]
        a1.bar(x + (j - 1) * w, mu, w - 0.03, color=col, label=label, yerr=sd, error_kw={"ecolor": INK2, "elinewidth": 0.8, "capsize": 1.5})
    a1.axhline(0.5, color=INK2, ls="--", lw=1)
    a1.set_xticks(x, [names[c] for c in configs], fontsize=8); a1.set_ylim(0, 1.05); a1.set_ylabel("Case accuracy")
    a1.legend(frameon=False, fontsize=7, loc="upper left"); a1.grid(axis="y", color=GRID, lw=0.7); a1.set_axisbelow(True)
    sts = [base[model]["sts_spearman"] if c == "base" else agg[(model, c)]["sts_spearman"][0] for c in configs]
    a2.bar(x, sts, 0.6, color=INK2)
    for xi, v in zip(x, sts):
        a2.text(xi, v + 0.015, f"{v:.3f}", ha="center", fontsize=7)
    a2.set_xticks(x, [names[c] for c in configs], fontsize=7); a2.set_ylim(0, 1); a2.set_ylabel("STS-B-ru (Spearman)")
    a2.grid(axis="y", color=GRID, lw=0.7); a2.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(OUT / "fig4_finetuning.png", dpi=300); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = json.load(open(RES / "baselines.json", encoding="utf-8"))
    fig_case_acc(base); fig_sims(base)
    p = RES / "finetune.json"
    if p.exists():
        fig_finetune(base, aggregate_ft(json.load(open(p, encoding="utf-8"))))
    print(sorted(x.name for x in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
