"""Шаг 1. Генерация синтетических четвёрок и загрузка внешних наборов.

    python -m scripts.build_data
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from rolecase.generate_ru import generate, save_jsonl
from rolecase.lexicon import DOMAINS, GENERIC_VERBS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXT = DATA / "external"


def check_disjoint() -> None:
    tr = {w for d in DOMAINS.values() for w in d["train"]} | {v for d in DOMAINS.values() for v in d["verbs_train"]} | set(GENERIC_VERBS["train"])
    te = {w for d in DOMAINS.values() for w in d["test"]} | {v for d in DOMAINS.values() for v in d["verbs_test"]} | set(GENERIC_VERBS["test"])
    common = tr & te
    assert not common, f"слова пересекаются между train и test: {common}"


def main() -> None:
    check_disjoint()
    train = generate("train", n_per_domain=132, seed=13)
    test = generate("test", n_per_domain=60, seed=29)
    save_jsonl(train, DATA / "ru_synth_train.jsonl")
    save_jsonl(test, DATA / "ru_synth_test.jsonl")
    print(f"синтетика: train {len(train)}, test {len(test)}")

    EXT.mkdir(parents=True, exist_ok=True)
    # STS-B (русский перевод) — проверка, что общая семантика не испортилась.
    for part in ("train", "test"):
        p = hf_hub_download("ai-forever/ru-stsbenchmark-sts", f"data/sts_rumteb_{part}.json", repo_type="dataset")
        rows = json.load(open(p, encoding="utf-8"))
        json.dump(rows, open(EXT / f"sts_ru_{part}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(f"STS-B ru {part}: {len(rows)}")

    # RuHNP — общие «трудные непарафразы» (в основном отрицания и антонимы).
    rng = random.Random(7)
    for part, n in (("train", 1500), ("test", 400)):
        df = pd.read_parquet(hf_hub_download("deepvk/ru-HNP", f"{part}.parquet", repo_type="dataset"))
        df = df.sample(n=n, random_state=7)
        with open(EXT / f"ruhnp_{part}.jsonl", "w", encoding="utf-8") as f:
            for _, r in df.iterrows():
                i = rng.randrange(min(len(r["pos"]), len(r["neg"])))
                f.write(json.dumps({"query": r["query"], "pos": r["pos"][i], "neg": r["neg"][i]},
                                   ensure_ascii=False) + "\n")
        print(f"RuHNP {part}: {n}")


if __name__ == "__main__":
    main()
