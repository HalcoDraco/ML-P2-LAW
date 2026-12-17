"""Reproduce marginal bootstrap intervals and conservative paired Sudoku p bounds."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom, binomtest

from law_refinement.paths import OUTPUTS, RESULTS

INPUTS = RESULTS / 'training' / 'post_training'      # shipped inputs: CSVs and the Sudoku summaries
OUTPUT = OUTPUTS / 'training' / 'post_training'      # regenerated tables; compare with INPUTS


def marginal(hits, total):
    # Resampling n binary outcomes gives Binomial(n, observed accuracy) exactly.
    return tuple(100 * binom.ppf([.025, .975], total, hits / total) / total)


def paired_p_bound(a, b, n):
    # Enumerate every feasible overlap of the two sets of correct predictions.
    # No inferred or independently resampled pairing is substituted for missing rows.
    return max(binomtest(b-overlap, a+b-2*overlap).pvalue
               for overlap in range(max(0, a+b-n), min(a, b)+1))


def paired_interval(gains, losses, n):
    rng = np.random.default_rng(433)
    g, l, _ = rng.multinomial(
        n, [gains/n, losses/n, 1-(gains+losses)/n], size=100000
    ).T
    return np.percentile(100*(g-l)/n, [2.5,97.5])


def main():
    rows = []
    with (INPUTS / 'maze_test_5000.csv').open() as stream:
        for r in csv.DictReader(stream):
            k, n = int(r['valid']), int(r['n'])
            lo, hi = marginal(k, n)
            rows.append(dict(task='maze', method=r['variant'], passes=r['nfe'],
                             n=n, hits=k, accuracy=100*k/n, ci_low=lo, ci_high=hi))
    paths = {
        'released': 'sudoku-75-25-report-eval-20261211/published',
        'rollout': 'sudoku-75-25-report-eval-20261211/36142574',
        'rollout_corruption': 'sudoku-carry-eval-4090-EhWWaH/36199347',
    }
    for method, path in paths.items():
        record = json.loads((INPUTS / 'sudoku_summaries' / path / 'summary.json').read_text())['official/180']
        k, n = record['correct'], record['total']
        lo, hi = marginal(k,n)
        rows.append(dict(task='sudoku', method=method, passes=180, n=n,
                         hits=k, accuracy=100*k/n, ci_low=lo, ci_high=hi))
    for n, a, b in [(1319,764,772),(3154,2022,2058)]:
        for method,k in [('released',a),('revisions',b)]:
            lo,hi=marginal(k,n)
            rows.append(dict(task='gsm8k',method=method,passes=64,n=n,
                             hits=k,accuracy=100*k/n,ci_low=lo,ci_high=hi))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT/'report_accuracy_intervals.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    pairs=[]
    for method,a in [('released',1921),('rollout',1894)]:
        p=paired_p_bound(a,1953,2000)
        pairs.append(dict(reference=method,candidate='rollout_corruption',n=2000,
                          difference_pp=100*(1953-a)/2000,p_upper_bound=p))
    with (OUTPUT/'sudoku_p_bounds.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=pairs[0]);writer.writeheader();writer.writerows(pairs)
    changes=[]
    with (INPUTS/'maze_test_5000.csv').open() as f:
        for r in csv.DictReader(f):
            for ref in ('base','reference'):
                if r['variant']==ref:
                    continue
                n=int(r['n'])
                g,l=int(r[ref+'_gains']),int(r[ref+'_losses'])
                lo,hi=paired_interval(g,l,n)
                changes.append(dict(task='maze',reference=ref,candidate=r['variant'],
                                    passes=r['nfe'],n=n,gains=g,losses=l,
                                    delta_pp=100*(g-l)/n,ci_low=lo,ci_high=hi))
    with (INPUTS/'maze_test_contrasts_5000.csv').open() as f:
        r=next(r for r in csv.DictReader(f)
               if (r['model_budget'],r['control_budget'])==('semantic-16','reference-128'))
        n,g,l=int(r['n']),int(r['gains']),int(r['losses'])
        lo,hi=paired_interval(g,l,n)
        changes.append(dict(task='maze',reference='reference_128',candidate='semantic_16',
                            passes=16,n=n,gains=g,losses=l,
                            delta_pp=100*(g-l)/n,ci_low=lo,ci_high=hi))
    for source in ('gsm_official_lab.csv','gsm_replication.csv'):
        with (INPUTS/source).open() as f:
            for r in csv.DictReader(f):
                if source=='gsm_replication.csv' and (r['reference'],r['candidate'])!=('base_single','10_single'):
                    continue
                n,g,l=int(r['n']),int(r['gains']),int(r['losses'])
                lo,hi=paired_interval(g,l,n)
                changes.append(dict(task='gsm8k',reference='base',candidate='revisions',
                                    passes=int(r.get('nfe',64)),n=n,gains=g,losses=l,
                                    delta_pp=100*(g-l)/n,ci_low=lo,ci_high=hi))
    with (OUTPUT/'report_paired_intervals.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=changes[0]);writer.writeheader();writer.writerows(changes)
    print(pairs)


if __name__=='__main__':
    main()
