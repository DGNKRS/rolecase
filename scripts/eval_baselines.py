"""Шаг 2. Замер готовых моделей (без дообучения) и NLI.

    python -m scripts.eval_baselines
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from rolecase.encoders import NEURAL_MODELS, NLIScorer, STEncoder, TfidfEncoder
from rolecase.evaluate import eval_roles, eval_ruhnp, eval_sts, load_sets

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def run_nli(sets: dict) -> dict:
    """NLI: посылка O, гипотезы P, C, S. Верно: P следует, C и S — не следуют."""
    nli = NLIScorer()
    out = {}
    for name, items in sets.items():
        prem, hyp = [], []
        for it in items:
            for v in ("P", "C", "S"):
                prem.append(it["O"]); hyp.append(it[v])
        pr = nli.probs(prem, hyp).reshape(len(items), 3, -1)
        ent = pr[:, :, nli.i_ent]
        con = pr[:, :, nli.i_con]
        arg_ent = pr.argmax(-1) == nli.i_ent
        out[name] = {
            "case_acc": float(np.mean(ent[:, 0] > ent[:, 1])),
            "order_acc": float(np.mean(ent[:, 0] > ent[:, 2])),
            "p_ent_P": float(ent[:, 0].mean()), "p_ent_C": float(ent[:, 1].mean()), "p_ent_S": float(ent[:, 2].mean()),
            "p_con_C": float(con[:, 1].mean()), "p_con_S": float(con[:, 2].mean()),
            "P_entailed": float(arg_ent[:, 0].mean()),
            "C_not_entailed": float(1 - arg_ent[:, 1].mean()),
            "S_not_entailed": float(1 - arg_ent[:, 2].mean()),
            "n": len(items),
        }
        print(f"  NLI {name}: {out[name]}")
    return out


def main() -> None:
    RES.mkdir(exist_ok=True)
    sets = load_sets()
    path, ipath = RES / "baselines.json", RES / "baselines_items.json"
    results = json.load(open(path, encoding="utf-8")) if path.exists() else {}
    per_item = json.load(open(ipath, encoding="utf-8")) if ipath.exists() else {}

    encoders = [("tfidf_word", lambda: TfidfEncoder("word")), ("tfidf_lemma", lambda: TfidfEncoder("lemma")),
                ("tfidf_char", lambda: TfidfEncoder("char"))]
    encoders += [(m["name"], (lambda m=m: STEncoder(m["id"], m["name"], m["prefix"]))) for m in NEURAL_MODELS]

    for key, make in encoders:
        if key in results:      # уже посчитано — не пересчитываем
            continue
        t0 = time.time()
        enc = make()
        skip = ("kk_pilot",) if key == "tfidf_lemma" else ()   # лемматизатора для казахского нет
        summ, items = eval_roles(enc, sets, skip=skip)
        summ["sts_spearman"] = eval_sts(enc)
        summ["ruhnp_auc"] = eval_ruhnp(enc)
        summ["name"] = enc.name
        results[key], per_item[key] = summ, items
        print(f"{enc.name}: synth case={summ['ru_synth']['case_acc']:.3f} nat case={summ['ru_natural']['case_acc']:.3f} "
              f"sts={summ['sts_spearman']:.3f} hnp={summ['ruhnp_auc']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        json.dump(results, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        json.dump(per_item, open(ipath, "w", encoding="utf-8"), ensure_ascii=False)
        del enc

    json.dump(run_nli(sets), open(RES / "nli.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
