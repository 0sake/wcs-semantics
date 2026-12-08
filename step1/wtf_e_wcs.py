
# here we are trying to reproduce ZKRT (2018) epsilon and beta for every WCS language with the authors' released IB model. 
# The ZKRT code is imported from clone/ib-color-naming/, the copy that already holds the chip files (data/chip.txt, data/cnum-vhcm-lab-new.txt) that src/figures.py needs.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# (1) connecting the ZKRT code
REPO = Path(__file__).resolve().parents[1]
ZKRT = REPO / 'clone' / 'ib-color-naming'
sys.path.insert(0, str(ZKRT))
from src import ib_naming_model  # noqa: E402

# constants 
N_CHIPS = 330
MIN_ANSWERS_PER_CHIP = 5          # from ZKRT Methods: "at least five responses per chip"

# The 15-language list hard-coded in clone/ib-color-naming/bootstrap.py
# because source is unknown: 12 of these pass the five-answers rule in term.txt.
# we'll keep it only as a flag for comparison
COLLEAGUE_EXCLUDED = {7, 19, 20, 25, 27, 31, 38, 48, 70, 78, 80, 88, 91, 92, 93}

# ZKRT Table 1 (LI source, IB model), mean (SD) over languages
PAPER = dict(eps=(0.18, 0.07), gnid=(0.18, 0.10), beta=(1.03, 0.01))

# (2) reading the term.txt
def load_terms(path=REPO / 'term.txt'):
    #One row per answer: language, speaker, chip (1..330), term code
    t = pd.read_csv(path, sep='\t', header=None,
                    names=['lang', 'speaker', 'chip', 'term'],
                    dtype={'term': str}, keep_default_na=False)   # keeps the real code 'NA'
    return t[t.term != '*']                                       # '*' = no answer

# (3) pooling 
def naming_table(answers):
    #Pooled naming system p(word | chip): share of answering speakers, chips 1..330
    counts = pd.crosstab(answers.chip, answers.term).reindex(range(1, N_CHIPS + 1), fill_value=0)
    c = counts.values.astype(float)
    row = c.sum(axis=1, keepdims=True)
    if (row == 0).any():
        raise ValueError(f'{int((row == 0).sum())} chips have no answer')
    return c / row

# (4) cycle for all languages
def main():
    model = ib_naming_model.load_model(model_dir=str(REPO / 'step1' / 'models') + '/')
    terms = load_terms()
    rows = []
    for lang, answers in terms.groupby('lang'):
        per_chip = answers.groupby('chip').size().reindex(range(1, N_CHIPS + 1), fill_value=0)
        r = dict(lang=lang,
                 n_speakers=answers.speaker.nunique(),
                 n_terms=answers.term.nunique(),
                 min_answers_per_chip=int(per_chip.min()),
                 passes_rule=bool(per_chip.min() >= MIN_ANSWERS_PER_CHIP),
                 in_colleague_95=lang not in COLLEAGUE_EXCLUDED)
        if per_chip.min() > 0:
            pW_M = naming_table(answers)
            eps, gnid, beta, _ = model.fit(pW_M)
            r.update(eps=eps, beta=beta, gnid=gnid,
                     complexity=model.complexity(pW_M), accuracy=model.accuracy(pW_M))
        rows.append(r) 
        print(f"L{lang:<4} n={r['n_speakers']:<3} beta={r.get('beta', np.nan):.3f} eps={r.get('eps', np.nan):.4f}")
    
# (5) saving resukts and comparing to the article's data
    res = pd.DataFrame(rows)
    out = REPO / 'step1' / 'results'
    out.mkdir(exist_ok=True)
    res.to_csv(out / 'zkrt_eps_beta.csv', index=False)

    print('\nmean (SD) over languages; paper: eps 0.18 (0.07), gNID 0.18 (0.10), beta 1.03 (0.01)')
    for name, mask in [('all with answers on every chip', res.eps.notna()),
                       ('five-answers rule', res.passes_rule),
                       ("colleague's 95", res.in_colleague_95)]:
        s = res[mask]
        print(f'{name:<32} n={len(s):<4}' + '  '.join(
            f'{k} {s[k].mean():.3f} ({s[k].std():.3f})' for k in ['eps', 'gnid', 'beta']))
    return res


if __name__ == '__main__':
    main()
