"""Метрики чувствительности к ролям и бутстрэп-интервалы."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

VARIANTS = ["O", "P", "P2", "C", "S"]

# Пары с одинаковым смыслом и с разным смыслом.
POS_PAIRS = [("O", "P"), ("C", "S"), ("O", "P2"), ("P", "P2")]
NEG_PAIRS = [("O", "C"), ("O", "S"), ("P", "C"), ("P", "S")]


def _win(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """1, если a > b; 0.5 при равенстве (с допуском), иначе 0."""
    d = a - b
    return np.where(np.abs(d) < 1e-6, 0.5, (d > 0).astype(float))


def pair_sims(items: list[dict], emb: dict[str, np.ndarray]) -> dict[tuple[str, str], np.ndarray]:
    """Косинусы для всех нужных пар; emb[v] — матрица (n, d) нормированных векторов варианта v."""
    sims = {}
    for a, b in POS_PAIRS + NEG_PAIRS:
        if a in emb and b in emb:
            sims[(a, b)] = np.sum(emb[a] * emb[b], axis=1)
    return sims


def item_scores(sims: dict[tuple[str, str], np.ndarray]) -> dict[str, np.ndarray]:
    """Поэлементные показатели для каждой четвёрки."""
    case = _win(sims[("O", "P")], sims[("O", "C")])     # перестановка с сохранением смысла ближе, чем смена падежей
    order = _win(sims[("O", "P")], sims[("O", "S")])    # ... ближе, чем перестановка ролей
    swap = _win(sims[("C", "S")], sims[("O", "C")])     # C ближе к S (тот же смысл), чем к O (тот же порядок)
    strict = ((case == 1) & (order == 1) & (swap == 1)).astype(float)
    return {
        "case_acc": case, "order_acc": order, "swap_acc": swap, "strict_acc": strict,
        "margin_case": sims[("O", "P")] - sims[("O", "C")],
        "sim_OP": sims[("O", "P")], "sim_OC": sims[("O", "C")], "sim_OS": sims[("O", "S")],
    }


def pair_auc(sims: dict[tuple[str, str], np.ndarray], idx: np.ndarray | None = None) -> float:
    pos = [v for k, v in sims.items() if k in POS_PAIRS]
    neg = [v for k, v in sims.items() if k in NEG_PAIRS]
    if idx is not None:
        pos = [v[idx] for v in pos]
        neg = [v[idx] for v in neg]
    y = np.r_[np.ones(sum(len(v) for v in pos)), np.zeros(sum(len(v) for v in neg))]
    s = np.r_[np.concatenate(pos), np.concatenate(neg)]
    return float(roc_auc_score(y, s))


def summarize(sims: dict, n_boot: int = 1000, seed: int = 0) -> dict:
    """Средние показатели и 95% бутстрэп-интервалы (ресэмплинг четвёрок)."""
    per = item_scores(sims)
    n = len(per["case_acc"])
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in ("case_acc", "order_acc", "strict_acc", "auc")}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        for k in ("case_acc", "order_acc", "strict_acc"):
            boots[k].append(per[k][idx].mean())
        boots["auc"].append(pair_auc(sims, idx))
    out = {k: float(per[k].mean()) for k in per}
    out["auc"] = pair_auc(sims)
    for k, v in boots.items():
        out[f"{k}_lo"], out[f"{k}_hi"] = (float(x) for x in np.percentile(v, [2.5, 97.5]))
    out["n"] = n
    return out
