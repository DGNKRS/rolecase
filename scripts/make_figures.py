"""Шаг 4. Таблицы и графики для отчёта.

    python -m scripts.make_figures
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "docs" / "img"

# Категориальные цвета в фиксированном порядке (палитра проверена на дальтонизм).
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SETS = [("ru_synth", "RU синтетика (420)", C1), ("ru_natural", "RU вручную (50)", C2), ("kk_pilot", "KK пилот (30)", C3)]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
})


def _style(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_case_acc(base: dict) -> None:
    keys = list(base)
    names = [base[k]["name"] for k in keys]
    y = np.arange(len(keys))
    h = 0.26
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(keys) + 1.4))
    for j, (s, label, col) in enumerate(SETS):
        vals, lo, hi = [], [], []
        for k in keys:
            r = base[k].get(s)
            vals.append(r["case_acc"] if r else np.nan)
            lo.append(r["case_acc"] - r["case_acc_lo"] if r else 0)
            hi.append(r["case_acc_hi"] - r["case_acc"] if r else 0)
        pos = y + (j - 1) * h
        ax.barh(pos, vals, height=h - 0.04, color=col, label=label)
        ax.errorbar(vals, pos, xerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
    ax.axvline(0.5, color=INK2, ls="--", lw=1)
    ax.text(0.5, -0.9, " случайный уровень", color=INK2, fontsize=8, va="center")
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Case-accuracy: доля четвёрок, где sim(O, P) > sim(O, C)")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_case_acc.png", dpi=180)
    plt.close(fig)


def fig_sims(base: dict, set_name: str = "ru_natural") -> None:
    keys = [k for k in base if set_name in base[k]]
    names = [base[k]["name"] for k in keys]
    y = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(keys) + 1.4))
    for k_i, k in enumerate(keys):
        r = base[k][set_name]
        ax.plot([min(r["sim_OP"], r["sim_OC"], r["sim_OS"]), max(r["sim_OP"], r["sim_OC"], r["sim_OS"])],
                [k_i, k_i], color=GRID, lw=2, zorder=1)
    for field, label, col in (("sim_OP", "O–P: тот же смысл, другой порядок", C1),
                              ("sim_OC", "O–C: другой смысл, тот же порядок", C2),
                              ("sim_OS", "O–S: другой смысл, роли переставлены", C3)):
        ax.scatter([base[k][set_name][field] for k in keys], y, s=46, color=col, label=label, zorder=3,
                   edgecolor=SURF, linewidth=1.5)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel("Средний косинус с исходным предложением O (набор RU вручную)")
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_sims.png", dpi=180)
    plt.close(fig)


def aggregate_ft(ft: dict) -> dict:
    """Среднее и стандартное отклонение по сидам: {(model, config): {metric: (mean, std)}}."""
    groups = defaultdict(list)
    for r in ft.values():
        groups[(r["model"], r["config"])].append(r)
    out = {}
    for key, rs in groups.items():
        m = {}
        for s, _, _ in SETS:
            for met in ("case_acc", "order_acc", "strict_acc", "auc"):
                v = [r[s][met] for r in rs]
                m[f"{s}.{met}"] = (float(np.mean(v)), float(np.std(v)))
        for met in ("sts_spearman", "ruhnp_auc"):
            v = [r[met] for r in rs]
            m[met] = (float(np.mean(v)), float(np.std(v)))
        m["n_seeds"] = len(rs)
        out[key] = m
    return out


def fig_finetune(base: dict, agg: dict, model: str) -> None:
    names = {"исходная": "исходная", "case": "+ падежные\nнегативы", "hnp": "+ RuHNP\n(контроль)", "case+hnp": "+ оба"}
    configs = ["исходная"] + [c for c in ("case", "hnp", "case+hnp") if (model, c) in agg]
    labels = [names[c] for c in configs]
    x = np.arange(len(configs))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
    w = 0.26
    for j, (s, label, col) in enumerate(SETS):
        means, stds = [], []
        for c in configs:
            if c == "исходная":
                means.append(base[model][s]["case_acc"]); stds.append(0)
            else:
                mu, sd = agg[(model, c)][f"{s}.case_acc"]; means.append(mu); stds.append(sd)
        a1.bar(x + (j - 1) * w, means, width=w - 0.03, color=col, label=label, yerr=stds,
               error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
    a1.axhline(0.5, color=INK2, ls="--", lw=1)
    a1.set_xticks(x, labels)
    a1.set_ylim(0, 1.05)
    a1.set_ylabel("Case-accuracy")
    a1.legend(frameon=False, fontsize=8, loc="upper left")
    _style(a1, "y")
    sts = [base[model]["sts_spearman"]] + [agg[(model, c)]["sts_spearman"][0] for c in configs[1:]]
    sd = [0] + [agg[(model, c)]["sts_spearman"][1] for c in configs[1:]]
    a2.bar(x, sts, width=0.6, color=INK2, yerr=sd, error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 2})
    for xi, v in zip(x, sts):
        a2.text(xi, v + 0.015, f"{v:.3f}", ha="center", fontsize=8, color=INK)
    a2.set_xticks(x, labels, fontsize=8)
    a2.set_ylim(0, 1)
    a2.set_ylabel("STS-B ru, Спирмен")
    _style(a2, "y")
    fig.suptitle(f"Дообучение {base[model]['name']} (среднее по {agg[(model, configs[-1])]['n_seeds']} сидам ± ст. откл.)", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / f"fig3_finetune_{model}.png", dpi=180)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    base = json.load(open(RES / "baselines.json", encoding="utf-8"))
    fig_case_acc(base)
    fig_sims(base)
    ft_path = RES / "finetune.json"
    if ft_path.exists():
        agg = aggregate_ft(json.load(open(ft_path, encoding="utf-8")))
        json.dump({f"{k[0]}|{k[1]}": v for k, v in agg.items()},
                  open(RES / "finetune_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        for model in {k[0] for k in agg}:
            fig_finetune(base, agg, model)
    print("готово:", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
