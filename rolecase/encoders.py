"""Кодировщики предложений: лексические базовые методы и нейросетевые модели."""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

_WORD = re.compile(r"[\w\-]+", re.UNICODE)


@lru_cache(maxsize=1)
def _morph():
    import pymorphy3
    return pymorphy3.MorphAnalyzer()


def _lemmas(text: str) -> str:
    m = _morph()
    return " ".join(m.parse(w)[0].normal_form for w in _WORD.findall(text.lower()))


class TfidfEncoder:
    """TF-IDF по словоформам, леммам или символьным n-граммам.

    Словарь строится на тех предложениях, которые кодируются в одном вызове
    (все предложения набора), — для диагностики этого достаточно.
    """

    def __init__(self, kind: str = "word"):
        self.kind = kind
        self.name = {"word": "TF-IDF (словоформы)", "lemma": "TF-IDF (леммы)", "char": "TF-IDF (символы 2–4)"}[kind]

    def encode(self, sentences: list[str]) -> np.ndarray:
        if self.kind == "word":
            vec = TfidfVectorizer(token_pattern=r"[\w\-]+", lowercase=True)
            X = vec.fit_transform(sentences)
        elif self.kind == "lemma":
            vec = TfidfVectorizer(token_pattern=r"[\w\-]+", lowercase=False)
            X = vec.fit_transform([_lemmas(s) for s in sentences])
        else:
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True)
            X = vec.fit_transform(sentences)
        return normalize(X).toarray()


class STEncoder:
    """Обёртка над sentence-transformers с префиксом (для e5 / USER)."""

    def __init__(self, model_id: str, name: str | None = None, prefix: str = "", device: str = "cpu"):
        from sentence_transformers import SentenceTransformer
        self.model_id = model_id
        self.name = name or model_id.split("/")[-1]
        self.prefix = prefix
        self.model = SentenceTransformer(model_id, device=device)

    def encode(self, sentences: list[str]) -> np.ndarray:
        texts = [self.prefix + s for s in sentences]
        return self.model.encode(texts, batch_size=64, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)


# Модели для сравнения. prefix — как рекомендуют авторы моделей для симметричных задач.
NEURAL_MODELS = [
    {"id": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "name": "multi-MiniLM-L12", "prefix": ""},
    {"id": "sentence-transformers/LaBSE", "name": "LaBSE", "prefix": ""},
    {"id": "intfloat/multilingual-e5-small", "name": "mE5-small", "prefix": "query: "},
    {"id": "intfloat/multilingual-e5-base", "name": "mE5-base", "prefix": "query: "},
    {"id": "cointegrated/rubert-tiny2", "name": "rubert-tiny2", "prefix": ""},
    {"id": "deepvk/USER-base", "name": "USER-base", "prefix": "query: "},
]


class NLIScorer:
    """Кросс-энкодер NLI: вероятность следования гипотезы из посылки."""

    def __init__(self, model_id: str = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.name = "mDeBERTa-NLI"
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).eval()
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.i_ent, self.i_con = labels["entailment"], labels["contradiction"]

    def probs(self, premises: list[str], hypotheses: list[str], batch: int = 32) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(premises), batch):
                enc = self.tok(premises[i:i + batch], hypotheses[i:i + batch], padding=True,
                               truncation=True, return_tensors="pt")
                out.append(self.torch.softmax(self.model(**enc).logits, -1).numpy())
        return np.concatenate(out)
