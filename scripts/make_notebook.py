"""Собирает и выполняет experiment.ipynb (небольшой воспроизводимый эксперимент)."""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("# Эксперимент: порядок слов против падежа\n\n"
       "Проверяем, отличает ли кодировщик предложений **«Пациента осматривает врач»** (тот же смысл, другой порядок) "
       "от **«Врача осматривает пациент»** (другой смысл, тот же порядок лемм), и учим его этому.\n\n"
       "План: 1) данные → 2) базовые методы и исходная модель → 3) NLI → 4) дообучение на падежных тройках → 5) сравнение «до/после»."),
    code("import os, json, random, time, warnings\n"
         "os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'; os.environ['TRANSFORMERS_VERBOSITY'] = 'error'\n"
         "warnings.filterwarnings('ignore')\n"
         "import numpy as np, pandas as pd, matplotlib.pyplot as plt\n"
         "from rolecase.generate_ru import make_quad, load_jsonl\n"
         "from rolecase.encoders import TfidfEncoder, STEncoder, NLIScorer\n"
         "from rolecase.evaluate import load_sets, eval_roles\n"
         "random.seed(0); np.random.seed(0)"),
    md("## 1. Данные\n\nГенератор склоняет слова через pymorphy3. Пример одной четвёрки:"),
    code("q = make_quad('врач', 'пациент', 'осматривать', adj_a='опытный')\n"
         "pd.DataFrame({'вариант': ['O исходное', 'P тот же смысл (OVS)', 'C смена падежей', 'S смена ролей'],\n"
         "              'предложение': [q.O, q.P, q.C, q.S]})"),
    code("sets = load_sets()\n"
         "sets['ru_synth'] = random.Random(1).sample(sets['ru_synth'], 150)   # подвыборка для скорости\n"
         "{k: len(v) for k, v in sets.items()}"),
    code("pd.DataFrame(sets['kk_pilot'][:3])[['O', 'P', 'C', 'S']]"),
    md("## 2. Базовые методы и исходная модель\n\n"
       "**Case-accuracy** — доля четвёрок, где cos(O, P) > cos(O, C). Случайный уровень 0.5."),
    code("def table(enc):\n"
         "    summ, _ = eval_roles(enc, sets, skip=('kk_pilot',) if enc.name.startswith('TF-IDF (леммы)') else ())\n"
         "    return {f'{s}': round(r['case_acc'], 3) for s, r in summ.items()}, summ\n\n"
         "rows, raw = {}, {}\n"
         "for enc in [TfidfEncoder('word'), TfidfEncoder('lemma')]:\n"
         "    rows[enc.name], raw[enc.name] = table(enc)\n"
         "base = STEncoder('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', 'MiniLM (исходная)')\n"
         "rows[base.name], raw[base.name] = table(base)\n"
         "pd.DataFrame(rows).T"),
    md("TF-IDF по словоформам видит окончания и решает синтетику идеально. TF-IDF по леммам окончаний не видит — около 0.5. "
       "Нейросетевая модель **хуже случайного уровня**: ей «Врача осматривает пациент» кажется ближе к исходному, чем верный парафраз."),
    code("s = raw['MiniLM (исходная)']['ru_natural']\n"
         "pd.Series({'cos(O,P) тот же смысл': s['sim_OP'], 'cos(O,C) смена падежей': s['sim_OC'], 'cos(O,S) смена ролей': s['sim_OS']}).round(3)"),
    md("## 3. NLI-модель\n\nПосылка O, гипотеза P / C. Верно: P следует из O, а C — нет."),
    code("nli = NLIScorer()\n"
         "for name in ('ru_natural', 'kk_pilot'):\n"
         "    it = sets[name]\n"
         "    pr = nli.probs([x['O'] for x in it] * 2, [x['P'] for x in it] + [x['C'] for x in it])\n"
         "    e = pr[:, nli.i_ent]; n = len(it)\n"
         "    print(f\"{name}: P(следует|P)={e[:n].mean():.2f}  P(следует|C)={e[n:].mean():.2f}  \"\n"
         "          f\"case-acc={np.mean(e[:n] > e[n:]):.2f}\")"),
    md("## 4. Дообучение на падежных трудных отрицательных примерах\n\n"
       "Тройки строятся из обучающих четвёрок. **Слова обучения и теста не пересекаются.** "
       "Казахских примеров в обучении нет."),
    code("from datasets import Dataset\n"
         "from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments\n"
         "from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss\n"
         "from sentence_transformers.sentence_transformer.training_args import BatchSamplers\n\n"
         "trip = []\n"
         "for q in load_jsonl('data/ru_synth_train.jsonl'):\n"
         "    trip += [(q['O'], q['P'], q['C']), (q['O'], q['P2'], q['S']), (q['C'], q['S'], q['O']), (q['P'], q['O'], q['S'])]\n"
         "random.Random(0).shuffle(trip); trip = trip[:1500]\n"
         "ds = Dataset.from_dict({'anchor': [t[0] for t in trip], 'positive': [t[1] for t in trip], 'negative': [t[2] for t in trip]})\n"
         "print(len(ds)); ds[0]"),
    code("model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', device='cpu')\n"
         "args = SentenceTransformerTrainingArguments(output_dir='models/_nb', num_train_epochs=2, per_device_train_batch_size=32,\n"
         "    learning_rate=5e-5, warmup_ratio=0.1, seed=0, batch_sampler=BatchSamplers.NO_DUPLICATES,\n"
         "    save_strategy='no', logging_steps=25, report_to='none', use_cpu=True, disable_tqdm=True)\n"
         "t0 = time.time()\n"
         "SentenceTransformerTrainer(model=model, args=args, train_dataset=ds, loss=MultipleNegativesRankingLoss(model)).train()\n"
         "print(f'обучение: {time.time() - t0:.0f} c')"),
    md("## 5. Сравнение «до / после»"),
    code("tuned = STEncoder.__new__(STEncoder); tuned.model, tuned.name, tuned.prefix = model, 'MiniLM + падежные негативы', ''\n"
         "rows[tuned.name], raw[tuned.name] = table(tuned)\n"
         "res = pd.DataFrame(rows).T; res"),
    code("from scipy.stats import spearmanr\n"
         "sts = json.load(open('data/external/sts_ru_test.json', encoding='utf-8'))[:600]\n"
         "def sts_score(enc):\n"
         "    X = enc.encode([r['sentence1'] for r in sts] + [r['sentence2'] for r in sts]); a, b = X[:600], X[600:]\n"
         "    return spearmanr((a * b).sum(1), [r['score'] for r in sts]).statistic\n"
         "print(f'STS-B ru (600 пар), Спирмен: до {sts_score(base):.3f}, после {sts_score(tuned):.3f}')"),
    code("labels = {'ru_synth': 'RU синтетика', 'ru_natural': 'RU вручную', 'kk_pilot': 'KK пилот'}\n"
         "x = np.arange(3); w = 0.38\n"
         "fig, ax = plt.subplots(figsize=(7, 3.6))\n"
         "for j, (name, col) in enumerate([('MiniLM (исходная)', '#2a78d6'), ('MiniLM + падежные негативы', '#eb6834')]):\n"
         "    v = [res.loc[name, k] for k in labels]\n"
         "    ax.bar(x + (j - .5) * w, v, w - .04, color=col, label=name)\n"
         "    for xi, vi in zip(x + (j - .5) * w, v): ax.text(xi, vi + .02, f'{vi:.2f}', ha='center', fontsize=9)\n"
         "ax.axhline(.5, ls='--', color='#52514e', lw=1); ax.text(2.45, .52, 'случайно', fontsize=8, color='#52514e', ha='right')\n"
         "ax.set_xticks(x, labels.values()); ax.set_ylim(0, 1.1); ax.set_ylabel('Case-accuracy')\n"
         "ax.spines[['top', 'right']].set_visible(False); ax.legend(frameon=False, fontsize=8, loc='upper left')\n"
         "plt.tight_layout(); plt.savefig('docs/img/fig_notebook.png', dpi=160); plt.show()"),
    code("def show(o, *others):\n"
         "    for enc in (base, tuned):\n"
         "        e = enc.encode([o, *others])\n"
         "        print(enc.name); [print(f'   {e[0] @ v:.3f}  {s}') for s, v in zip(others, e[1:])]\n"
         "show('Врач осматривает пациента.', 'Пациента осматривает врач.', 'Врача осматривает пациент.')\n"
         "show('Дәрігер науқасты тексерді.', 'Науқасты дәрігер тексерді.', 'Дәрігерді науқас тексерді.')"),
    md("## Вывод\n\n"
       "- Исходная модель опирается на **позицию слова**, а не на падеж: на естественных русских примерах она ошибается чаще, чем случайный выбор.\n"
       "- Дообучение на автоматически сгенерированных падежных парах (около минуты на CPU) заметно исправляет это на новых словах и на ручных предложениях, "
       "и частично переносится на казахский, которого не было в обучении.\n"
       "- Цена — небольшое снижение на STS-B; в основном проекте это проверяется на полном наборе."),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
nbf.write(nb, ROOT / "experiment.ipynb")
print("experiment.ipynb")
