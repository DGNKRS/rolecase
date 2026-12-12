"""Генератор русских минимальных четвёрок «порядок слов против падежа».

Для пары участников A (агенс) и B (пациенс) и глагола V строятся варианты:

    O   исходное          A.nom V B.acc    «Врач осматривает пациента»
    P   скрэмблинг (OVS)  B.acc V A.nom    «Пациента осматривает врач»      тот же смысл
    P2  скрэмблинг (SOV)  A.nom B.acc V    «Врач пациента осматривает»      тот же смысл
    C   смена падежей     A.acc V B.nom    «Врача осматривает пациент»      смысл другой, порядок лемм как в O
    S   смена ролей (SVO) B.nom V A.acc    «Пациент осматривает врача»      смысл другой, тот же, что у C

Ключевая пара — O/P против O/C. В P меняется порядок, но не смысл; в C меняются
только окончания, но смысл переворачивается. Модель, которая опирается на
позицию слова, а не на падеж, предпочтёт C.
"""
from __future__ import annotations

import itertools
import json
import random
from dataclasses import asdict, dataclass

import pymorphy3

from .lexicon import ADVERBIALS, DOMAINS, GENERIC_VERBS

_MORPH = pymorphy3.MorphAnalyzer()


@dataclass
class Quad:
    id: str
    split: str
    domain: str
    agent: str
    patient: str
    verb: str
    O: str
    P: str
    P2: str
    C: str
    S: str


def _noun(word: str):
    """Разбор существительного: берём одушевлённый NOUN в им. падеже ед. числа."""
    for p in _MORPH.parse(word):
        if p.tag.POS == "NOUN" and "anim" in p.tag and "nomn" in p.tag and "sing" in p.tag:
            return p
    raise ValueError(f"нет разбора одушевлённого существительного: {word}")


def _form(parse, grammemes: set[str]) -> str:
    inf = parse.inflect(grammemes)
    if inf is None:
        raise ValueError(f"не удалось просклонять {parse.word} в {grammemes}")
    return inf.word


def noun_forms(word: str) -> dict[str, str]:
    p = _noun(word)
    forms = {"nomn": word, "accs": _form(p, {"sing", "accs"})}
    if forms["accs"] == forms["nomn"]:
        raise ValueError(f"падежи совпадают (синкретизм): {word}")
    forms["gender"] = p.tag.gender or "masc"
    return forms


def adj_form(adj: str, gender: str, case: str) -> str:
    p = next(x for x in _MORPH.parse(adj) if x.tag.POS in ("ADJF", "PRTF"))
    g = {"sing", case}
    if gender in ("masc", "femn", "neut"):
        g.add(gender)
    # винительный падеж прилагательного при одушевлённом мужском роде = родительный
    if case == "accs" and gender == "masc":
        g.add("anim")
    return _form(p, g)


def verb_3sg(verb: str) -> str:
    for p in _MORPH.parse(verb):
        if p.tag.POS == "INFN" and "impf" in p.tag:
            inf = p.inflect({"pres", "3per", "sing"})
            if inf is not None:
                return inf.word
    raise ValueError(f"не удалось получить форму 3 л. ед. ч. наст. вр.: {verb}")


def _np(noun: dict, case: str, adj: str | None) -> str:
    n = noun[case]
    return f"{adj_form(adj, noun['gender'], case)} {n}" if adj else n


def _sent(adv: str, *parts: str) -> str:
    words = ([adv] if adv else []) + list(parts)
    s = " ".join(words)
    return s[0].upper() + s[1:] + "."


def make_quad(agent: str, patient: str, verb: str, adv: str = "", adj_a: str | None = None,
              adj_b: str | None = None, *, qid: str = "", split: str = "", domain: str = "") -> Quad:
    A, B, V = noun_forms(agent), noun_forms(patient), verb_3sg(verb)
    a_nom, a_acc = _np(A, "nomn", adj_a), _np(A, "accs", adj_a)
    b_nom, b_acc = _np(B, "nomn", adj_b), _np(B, "accs", adj_b)
    return Quad(
        id=qid, split=split, domain=domain, agent=agent, patient=patient, verb=verb,
        O=_sent(adv, a_nom, V, b_acc),
        P=_sent(adv, b_acc, V, a_nom),
        P2=_sent(adv, a_nom, b_acc, V),
        C=_sent(adv, a_acc, V, b_nom),
        S=_sent(adv, b_nom, V, a_acc),
    )


def generate(split: str, n_per_domain: int, seed: int = 13) -> list[Quad]:
    """Строит n_per_domain четвёрок на домен из слов указанной части словаря."""
    rng = random.Random(seed)
    out: list[Quad] = []
    for dname, d in DOMAINS.items():
        nouns = d[split]
        verbs = d[f"verbs_{split}"] + GENERIC_VERBS[split]
        combos = [(a, b, v) for a, b in itertools.permutations(nouns, 2) for v in verbs]
        rng.shuffle(combos)
        for i, (a, b, v) in enumerate(combos[:n_per_domain]):
            adv = rng.choice(ADVERBIALS)
            adj_a = rng.choice(d["adj"]) if rng.random() < 0.35 else None
            adj_b = rng.choice([x for x in d["adj"] if x != adj_a]) if rng.random() < 0.35 else None
            out.append(make_quad(a, b, v, adv, adj_a, adj_b, qid=f"{split}-{dname}-{i:03d}",
                                 split=split, domain=dname))
    return out


def save_jsonl(quads: list[Quad], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for q in quads:
            f.write(json.dumps(asdict(q), ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
