import numpy as np
import pytest

from rolecase.encoders import TfidfEncoder
from rolecase.generate_ru import generate, make_quad, noun_forms
from rolecase.metrics import item_scores, pair_sims
from rolecase.evaluate import encode_set
from scripts.build_data import check_disjoint


def test_quad_forms():
    q = make_quad("врач", "пациент", "осматривать")
    assert q.O == "Врач осматривает пациента."
    assert q.P == "Пациента осматривает врач."
    assert q.P2 == "Врач пациента осматривает."
    assert q.C == "Врача осматривает пациент."
    assert q.S == "Пациент осматривает врача."


def test_adjective_agreement():
    q = make_quad("мама", "брат", "будить", adj_a="весёлый", adj_b="младший")
    assert q.O == "Весёлая мама будит младшего брата."
    assert q.C == "Весёлую маму будит младший брат."


def test_syncretic_nouns_rejected():
    with pytest.raises(ValueError):
        noun_forms("мать")      # им. = вин.: падеж не различает роли


def test_train_test_disjoint():
    check_disjoint()
    tr, te = generate("train", 5), generate("test", 5)
    assert not {q.agent for q in tr} & {q.agent for q in te}


def test_surface_bow_uses_case_but_lemma_bow_cannot():
    items = [vars(make_quad("врач", "пациент", "осматривать")), vars(make_quad("учитель", "студент", "слушать"))]
    word = item_scores(pair_sims(items, encode_set(TfidfEncoder("word"), items)))
    lemma = item_scores(pair_sims(items, encode_set(TfidfEncoder("lemma"), items)))
    assert np.all(word["case_acc"] == 1.0)
    assert np.all(lemma["case_acc"] == 0.5)   # леммы одинаковы во всех вариантах — ничья
