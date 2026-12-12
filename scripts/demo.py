"""Сравнение исходной и дообученной модели на своих предложениях.

    python -m scripts.demo "Врач осматривает пациента." "Пациента осматривает врач." "Врача осматривает пациент."

Первое предложение — исходное, остальные сравниваются с ним.
"""
from __future__ import annotations

import sys
from pathlib import Path

from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
BASE = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TUNED = ROOT / "models" / "multi-MiniLM-L12-rolecase"


def main(sentences: list[str]) -> None:
    if len(sentences) < 2:
        sys.exit("нужно минимум два предложения: исходное и сравниваемые")
    models = {"исходная": SentenceTransformer(BASE, device="cpu")}
    if TUNED.exists():
        models["дообученная"] = SentenceTransformer(str(TUNED), device="cpu")
    print(f"Исходное: {sentences[0]}")
    for name, m in models.items():
        e = m.encode(sentences, normalize_embeddings=True)
        print(f"\n[{name}]")
        for s, v in zip(sentences[1:], e[1:]):
            print(f"  {float(e[0] @ v):.3f}  {s}")


if __name__ == "__main__":
    main(sys.argv[1:])
