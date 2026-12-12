# RoleCase: word order vs. case in Russian and Kazakh sentence encoders

Code and data for the article *"Word order or case? Diagnosing and repairing argument-role blindness of sentence encoders in Russian and Kazakh"* (B.Kh. Abdygalym, N.R. Degenbaev).

Existing adversarial paraphrase benchmarks (PAWS, PAWS-X, RuPAWS) follow English logic: meaning changes together with word order. In Russian and Kazakh, roles are marked by **case**, so the two cues can be separated:

| | Russian | Kazakh | Meaning vs. O | Lemma order vs. O |
|---|---|---|---|---|
| **O** original | Врач осматривает пациента. | Дәрігер науқасты тексерді. | – | – |
| **P** paraphrase | Пациента осматривает врач. | Науқасты дәрігер тексерді. | same | different |
| **C** case swap | Врача осматривает пациент. | Дәрігерді науқас тексерді. | **reversed** | **same** |
| **S** role swap | Пациент осматривает врача. | Науқас дәрігерді тексерді. | reversed | different |

A model that understands case should rate **P** closer to **O** than **C**. All tested neural encoders do the opposite on natural Russian sentences. Fine-tuning with case-based hard negatives fixes most of the problem.

## Contents

```
rolecase/                 generator (pymorphy3), encoders, metrics, evaluation
  lexicon.py              7 domains, disjoint train/test vocabulary
  generate_ru.py          O / P / P2 / C / S quadruples
data/
  ru_synth_train.jsonl    924 generated training quadruples
  ru_synth_test.jsonl     420 generated test quadruples (unseen words)
  ru_natural.json         50 hand-written Russian quadruples
  kk_pilot.json           30 Kazakh pilot quadruples
scripts/
  build_data.py           generate data, download STS-B-ru and RuHNP
  eval_baselines.py       evaluate off-the-shelf encoders and the NLI model
  finetune.py             case-aware contrastive fine-tuning (case / hnp / case+hnp)
  paper_figures.py        figures for the article
experiment.ipynb          small end-to-end reproduction (~5 min on CPU)
results/                  JSON metrics
tests/                    unit tests
```

## Quick start

```bash
pip install -r requirements.txt
python -m scripts.build_data
jupyter lab experiment.ipynb          # or run the full pipeline:
python -m scripts.eval_baselines
python -m scripts.finetune --model multi-MiniLM-L12 --configs case hnp case+hnp --seeds 0 1 2
python -m pytest -q tests
```

## Metrics

* **Case accuracy** — share of quadruples with cos(O, P) > cos(O, C). Chance = 0.5.
* **Order accuracy** — share with cos(O, P) > cos(O, S) (PAWS-style swap).
* **Paraphrase AUC** — separation of same-meaning pairs (O–P, O–P2, P–P2, C–S) from different-meaning pairs (O–C, O–S, P–C, P–S).

## Data sources

* STS-B-ru: [ai-forever/ru-stsbenchmark-sts](https://huggingface.co/datasets/ai-forever/ru-stsbenchmark-sts)
* RuHNP: [deepvk/ru-HNP](https://huggingface.co/datasets/deepvk/ru-HNP) (Apache-2.0)

External datasets are downloaded by `scripts/build_data.py` and are not stored in the repository.

## License

Code: MIT. RoleCase data (`data/*.json*`): CC BY 4.0.
