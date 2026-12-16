"""Compute the notebook result paragraphs from the exact arrays used for the figures."""
from collections import Counter
import numpy as np
from experiments_pablo.settled_wrong_detection.lib import report as rp


def span(values, fmt='.2f'):
    x = np.asarray(list(values))
    x = x[np.isfinite(x)]
    if not x.size:
        return 'unavailable'
    lo, hi = format(x.min(), fmt), format(x.max(), fmt)
    return lo if lo == hi else f'{lo} to {hi}'


def flags():
    from experiments_pablo.settled_wrong_detection.lib import models_report as mr
    lines = ['### Results', '', 'First doomed flags on B, with ranges across the four rules. '
             'The count in parentheses covers runs wrong at the flag that would have ended right without a reset.', '']
    for task, title in rp.TASKS.items():
        items = []
        for use, name in mr.CUTSETS.items():
            counts, missed = [], []
            for way in mr.WAYS:
                rows = mr.first_flags(task, way, use)
                counts.append(sum(r['doomed']['flags'] for r in rows))
                # A right answer at the flag may be wrong at the end. The three cases
                # separate only those that are wrong now and end right.
                missed.append(sum(r['doomed']['wrong_ends_right'] for r in rows))
            items.append(f'{name} {span(counts, ",d")} ({span(missed, ",d")})')
        lines.append(f'- **{title}** ' + ' · '.join(items))
    return '\n'.join(lines)


def macro():
    from experiments_pablo.settled_wrong_detection.lib import models_report as mr
    lines = ['### Results', '', 'Ranges across the four rules and all plotted budget and temperature settings on B.', '']
    for task, title in rp.TASKS.items():
        data = [mr.snapshot_scores(task, axis) for axis in ('N', 'T')]
        f1 = [f'{label.lower()} {span(x for _, scores, _, _ in data for v in scores[k].values() for x in v)}'
              for k, label in mr.CUTSETS.items()]
        ap = span(x for _, _, scores, _ in data for v in scores.values() for x in v)
        lines.append(f'- **{title}** Macro F1 with ' + ', '.join(f1) + f'. Macro AUPRC ranges from {ap}.')
    return '\n'.join(lines)


def policies():
    from experiments_pablo.settled_wrong_detection.lib import reset_best_accuracy as best
    lines = ['### Results', '', 'Each rule uses its most accurate cutoffs on A. The ranges below span the four '
             'rules on B. The tables give paired intervals for each comparison.', '']
    for task, title in rp.TASKS.items():
        row = best.best_results()['tasks'][task]
        items = []
        for name, key in [('Policy 1', 'reset_done'), ('Policy 5', 'resets_up_to_5')]:
            entries = [v[key] for v in row['ways'].values()]
            delta = span((100 * e['accuracy_minus_full'] for e in entries), '+.2f')
            passes = span((100 * e['passes'] for e in entries), '.1f')
            items.append(f'{name} changes accuracy by {delta} points and uses {passes}% of the passes.')
        lines.append(f"- **{title}** Full-run accuracy is {row['full_run_accuracy']:.2%}. " + ' '.join(items))
    return '\n'.join(lines)


def rescue():
    from experiments_pablo.settled_wrong_detection.lib import reset_policies as resets
    data = resets.runs_of_a()
    lines = ['### Results', '']
    for task, title in rp.TASKS.items():
        subset = data['task'] == task
        end = data['ends_right'][subset].astype(bool)
        fresh = data['fresh_ends_right'][subset]
        lines.append(f'- **{title}** On A, a fresh run corrects {fresh[~end].mean():.1%} of the '
                     f'{(~end).sum():,} wrong endings and keeps {fresh[end].mean():.1%} of the '
                     f'{end.sum():,} right endings correct.')
    return '\n'.join(lines)


def areas():
    from experiments_pablo.settled_wrong_detection.lib import settled_detection as sd
    lines = ['## Results', '', 'Area above 95% on B. The paired 95% intervals compare Chain with the single '
             'signal chosen separately for each setting, across the same 2,000 problem resamples.', '']
    for task, title in rp.TASKS.items():
        rows = {k: sd.summary(task, 'B', k) for k in (*sd.LEARNED, 'baseline_setting')}
        chain, baseline = rows['chain_risk'], rows['baseline_setting']
        diff = chain['area'] - baseline['area']
        lo, hi = np.percentile(chain['area_resampled'] - baseline['area_resampled'], [2.5, 97.5])
        values = ', '.join(f"{sd.LABELS[k]} {v['area']:.2f}" for k, v in rows.items())
        lines.append(f"- **{title}** {values}. Chain’s difference is {diff:+.2f} [{lo:+.2f}, {hi:+.2f}]. "
                     f"At the 100% target on A, Chain saves {chain['saved'][0]:.1f}% of passes "
                     f"and preserves {chain['kept'][0]:.2f}% of full-run accuracy on B.")
    return '\n'.join(lines)


def heads():
    from experiments_pablo.settled_wrong_detection.lib import settled_detection as sd
    from experiments_pablo.settled_wrong_detection.lib.W_F_report import NAMES
    counts = Counter(NAMES[sd.ROUTES[r]] for task in rp.TASKS for rule in sd.LEARNED
                     for r, _ in sd.chosen_combination(task, rule))
    assert sum(counts.values()) == 15
    return ('## Chosen heads\n\nAcross the 15 head selections, counting each use by a rule, the routes are '
            + ', '.join(f'**{label}** ({n})' for label, n in counts.most_common())
            + '. Cross-validation on A chooses the combination for each rule. B uses those configurations '
              'refit on all of A in stage 14.')
