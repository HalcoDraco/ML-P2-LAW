"""Aggregate paired long-budget GSM8K evaluations from the two evaluation logs."""
import argparse
import csv
from pathlib import Path

import numpy as np

from law_refinement.paths import OUTPUTS

from .paired_gsm import compare

OUT = OUTPUTS / 'training' / 'post_training'  # written here; the shipped copies are in results/training/post_training/
BUDGETS = (64, 128, 256)


def load(folder, arm, digest):
    lines = (folder / f'{arm}.log').read_text().splitlines()
    assert sum(line == f'start {arm} {digest}' for line in lines) == 2
    assert any(line.startswith('DONE ') for line in lines)
    scores = {}
    for line in lines:
        if line.startswith('GRADED '):
            _, n, model, flags = line.split()
            assert model == arm and len(flags) == 1319 and set(flags) <= set('01X')
            assert int(n) not in scores
            scores[int(n)] = list(flags)
    assert tuple(scores) == BUDGETS
    return scores


def interval(difference):
    # Resample paired question contributions, including the joint four-way contrast.
    values, counts = np.unique(difference, return_counts=True)
    n = len(difference)
    draws = np.random.default_rng(433).multinomial(n, counts/n, size=100000)
    return np.percentile((draws @ values)*100/n, [2.5,97.5])


def write_rows(name, rows):
    with (OUT / name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main(folder):
    with (OUT / 'gsm_test_summary.csv').open() as f:
        original = next(csv.DictReader(f))
    a = load(folder, 'base', original['base_sha256'])
    b = load(folder, '10', original['sha256'])
    assert a[64].count('1') == 764 and b[64].count('1') == 772
    pairs = [{'index':i, **{f'{arm}_{n}': scores[n][i]
             for arm,scores in [('base',a),('10',b)] for n in BUDGETS}} for i in range(1319)]
    write_rows('gsm_long_pairs.csv',pairs)
    summary = [dict(nfe=n, **compare(a[n],b[n]),p_holm='') for n in BUDGETS]
    first, second = sorted(summary[1:], key=lambda r:r['p_exact'])
    first['p_holm'] = min(1,2*first['p_exact'])
    second['p_holm'] = max(first['p_holm'],second['p_exact'])
    write_rows('gsm_long_summary.csv',summary)
    changes=[]
    for n in BUDGETS[1:]:
        delta = []
        for scores in (a,b):
            hits = lambda k: (np.array(scores[k])=='1').astype(int)
            delta.append(hits(n)-hits(64))
        for label,d in zip(['base','10','advantage'], [*delta,delta[1]-delta[0]]):
            lo,hi = interval(d)
            changes.append(dict(nfe=n,contrast=label,delta_pp=100*d.mean(),
                                lower_pp=lo,upper_pp=hi,net=int(d.sum()),
                                gained=int((d>0).sum()) if label!='advantage' else '',
                                lost=int((d<0).sum()) if label!='advantage' else ''))
    write_rows('gsm_long_changes.csv',changes)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs',type=Path)
    main(parser.parse_args().logs)
