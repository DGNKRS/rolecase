"""Шаг 3. Дообучение кодировщика на падежных трудных отрицательных примерах.

Конфигурации (одинаковые гиперпараметры, разные данные):
    case      — 1500 троек из синтетики train (слова не пересекаются с тестом)
    hnp       — 1500 троек RuHNP (общие трудные непарафразы) — контроль:
                помогает ли просто «больше трудных отрицательных примеров»
    case+hnp  — обе части вместе

    python -m scripts.finetune --model multi-MiniLM-L12 --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path

from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments)
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers

from rolecase.encoders import NEURAL_MODELS, STEncoder
from rolecase.evaluate import eval_roles, eval_ruhnp, eval_sts, load_sets
from rolecase.generate_ru import load_jsonl

ROOT = Path(__file__).resolve().parents[1]
DATA, RES, MODELS = ROOT / "data", ROOT / "results", ROOT / "models"
N_PER_SOURCE = 1500


def case_triplets(seed: int) -> list[tuple[str, str, str]]:
    """Тройки (якорь, тот же смысл, трудный отрицательный) из каждой четвёрки."""
    out = []
    for q in load_jsonl(DATA / "ru_synth_train.jsonl"):
        out += [(q["O"], q["P"], q["C"]),    # перестановка ≠ смена падежей
                (q["O"], q["P2"], q["S"]),   # SOV ≠ перестановка ролей
                (q["C"], q["S"], q["O"]),    # одинаковый смысл при разном порядке
                (q["P"], q["O"], q["S"])]    # P и S отличаются только окончаниями
    random.Random(seed).shuffle(out)
    return out[:N_PER_SOURCE]


def hnp_triplets() -> list[tuple[str, str, str]]:
    return [(r["query"], r["pos"], r["neg"]) for r in load_jsonl(DATA / "external" / "ruhnp_train.jsonl")][:N_PER_SOURCE]


def build(config: str, seed: int) -> Dataset:
    rows = []
    if "case" in config:
        rows += case_triplets(seed)
    if "hnp" in config:
        rows += hnp_triplets()
    random.Random(seed).shuffle(rows)
    return Dataset.from_dict({"anchor": [r[0] for r in rows], "positive": [r[1] for r in rows],
                              "negative": [r[2] for r in rows]})


def train(spec: dict, config: str, seed: int, out_dir: Path) -> SentenceTransformer:
    model = SentenceTransformer(spec["id"], device="cpu")
    ds = build(config, seed)
    if spec["prefix"]:
        ds = ds.map(lambda r: {k: spec["prefix"] + r[k] for k in ("anchor", "positive", "negative")})
    args = SentenceTransformerTrainingArguments(
        output_dir=str(out_dir), num_train_epochs=2, per_device_train_batch_size=32,
        learning_rate=5e-5, warmup_ratio=0.1, seed=seed, batch_sampler=BatchSamplers.NO_DUPLICATES,
        save_strategy="no", logging_steps=20, report_to="none", use_cpu=True,
    )
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=ds,
                                         loss=MultipleNegativesRankingLoss(model))
    trainer.train()
    return model


class _Wrapped(STEncoder):
    def __init__(self, model, name, prefix):  # noqa: D401 — повторно используем encode()
        self.model, self.name, self.prefix = model, name, prefix


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="multi-MiniLM-L12")
    ap.add_argument("--configs", nargs="+", default=["case", "hnp", "case+hnp"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--save", default="", help="конфигурация, модель которой сохранить (seed 0)")
    a = ap.parse_args()

    spec = next(m for m in NEURAL_MODELS if m["name"] == a.model)
    sets = load_sets()
    path = RES / "finetune.json"
    results = json.load(open(path, encoding="utf-8")) if path.exists() else {}
    for config in a.configs:
        for seed in a.seeds:
            key = f"{a.model}|{config}|{seed}"
            t0 = time.time()
            tmp = MODELS / "_tmp"
            model = train(spec, config, seed, tmp)
            enc = _Wrapped(model, f"{a.model} + {config}", spec["prefix"])
            summ, _ = eval_roles(enc, sets)
            summ["sts_spearman"], summ["ruhnp_auc"] = eval_sts(enc), eval_ruhnp(enc)
            summ.update(model=a.model, config=config, seed=seed, train_size=len(build(config, seed)))
            results[key] = summ
            json.dump(results, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print(f"{key}: synth={summ['ru_synth']['case_acc']:.3f} nat={summ['ru_natural']['case_acc']:.3f} "
                  f"kk={summ['kk_pilot']['case_acc']:.3f} sts={summ['sts_spearman']:.3f} "
                  f"hnp={summ['ruhnp_auc']:.3f} ({time.time() - t0:.0f}s)", flush=True)
            if config == a.save and seed == a.seeds[0]:
                model.save(str(MODELS / f"{a.model}-rolecase"))
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
