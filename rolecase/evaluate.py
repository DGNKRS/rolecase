"""Общий код замера кодировщика на всех наборах."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from .generate_ru import load_jsonl
from .metrics import VARIANTS, item_scores, pair_sims, summarize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def load_sets() -> dict[str, list[dict]]:
    return {
        "ru_synth": load_jsonl(DATA / "ru_synth_test.jsonl"),
        "ru_natural": json.load(open(DATA / "ru_natural.json", encoding="utf-8"))["items"],
        "kk_pilot": json.load(open(DATA / "kk_pilot.json", encoding="utf-8"))["items"],
    }


def encode_set(encoder, items: list[dict]) -> dict[str, np.ndarray]:
    variants = [v for v in VARIANTS if v in items[0]]
    flat = [it[v] for v in variants for it in items]
    X = encoder.encode(flat)
    n = len(items)
    return {v: X[i * n:(i + 1) * n] for i, v in enumerate(variants)}


def eval_roles(encoder, sets: dict[str, list[dict]], skip: tuple[str, ...] = ()) -> tuple[dict, dict]:
    summary, per_item = {}, {}
    for name, items in sets.items():
        if name in skip:
            continue
        sims = pair_sims(items, encode_set(encoder, items))
        summary[name] = summarize(sims)
        per_item[name] = {k: v.tolist() for k, v in item_scores(sims).items()}
    return summary, per_item


def eval_sts(encoder) -> float:
    rows = json.load(open(DATA / "external" / "sts_ru_test.json", encoding="utf-8"))
    # кодируем одним вызовом: у TF-IDF словарь должен быть общим
    X = encoder.encode([r["sentence1"] for r in rows] + [r["sentence2"] for r in rows])
    a, b = X[:len(rows)], X[len(rows):]
    return float(spearmanr(np.sum(a * b, 1), [r["score"] for r in rows]).statistic)


def eval_ruhnp(encoder) -> float:
    rows = load_jsonl(DATA / "external" / "ruhnp_test.jsonl")
    n_ = len(rows)
    X = encoder.encode([r["query"] for r in rows] + [r["pos"] for r in rows] + [r["neg"] for r in rows])
    q, p, n = X[:n_], X[n_:2 * n_], X[2 * n_:]
    sp, sn = np.sum(q * p, 1), np.sum(q * n, 1)
    y = np.r_[np.ones(len(sp)), np.zeros(len(sn))]
    return float(roc_auc_score(y, np.r_[sp, sn]))
