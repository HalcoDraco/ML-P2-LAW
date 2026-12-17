"""Extract compact, problem-level statistics from completed dynamics shards."""

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap(values, seed=1234, repeats=1000):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return [None, None]
    rng = np.random.default_rng(seed)
    estimates = []
    for start in range(0, repeats, 50):
        indices = rng.integers(0, len(values), size=(min(50, repeats-start), len(values)))
        estimates.extend(np.mean(values[indices], axis=1))
    return np.quantile(estimates, [.025, .975]).tolist()


def masks(task, row, tokens, prefix, eos):
    generated = np.arange(tokens.shape[-1]) >= prefix
    relevant = generated.copy()
    if task == 'math':
        ends = np.flatnonzero((tokens[-1] == eos) & generated)
        if len(ends):
            relevant &= np.arange(len(generated)) <= ends[0]
    elif task == 'sudoku':
        relevant[prefix:] = np.asarray(row['grid']) == 0
    else:
        relevant[prefix:] = np.asarray(row['grid']) == 2
    return generated, relevant


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    final = args.root / 'reports/final'
    archive = args.root / 'reports/compact_data'
    final.mkdir(exist_ok=True)
    archive.mkdir(exist_ok=True)
    accuracy, paired, final_stats, cases_table, curves, runtime = [], [], [], [], [], []
    for task in ['math', 'sudoku', 'maze']:
        root = args.root / 'results' / task
        protocol = json.loads((root/'protocol.json').read_text())
        point_indices = protocol['readouts']
        names = [protocol['points'][i] for i in point_indices]
        conditions = {}
        for condition in ['baseline', 'double_budget', 'independent_prior']:
            metadata, motion, entropy, changes = [], [], [], []
            final_ids = []
            first_timestamp, last_timestamp, seconds = float('inf'), 0, 0
            for batch in sorted((root/condition).glob('batch_*')):
                if not (batch/'complete.json').exists():
                    continue
                complete = json.loads((batch/'complete.json').read_text())
                records = json.loads((batch/'records.json').read_text())
                first_timestamp = min(first_timestamp, (batch/'complete.json').stat().st_mtime)
                last_timestamp = max(last_timestamp, (batch/'complete.json').stat().st_mtime)
                seconds += complete['seconds']
                with np.load(batch/'measurements.npz') as data:
                    relative = data['position_relative'][:, :, point_indices, :]
                    probability = data['probability_metrics']
                    tokens = data['tokens']
                    prefixes = data['prefix_lengths']
                    for i, row in enumerate(records):
                        generated, relevant = masks(task, row, tokens[i], int(prefixes[i]), protocol['eos_token'])
                        means = np.stack([relative[i][:, :, generated].mean(-1),
                                          relative[i][:, :, relevant].mean(-1)], -1)
                        ent = np.stack([probability[i][:, generated, 0].mean(-1),
                                        probability[i][:, relevant, 0].mean(-1)], -1)
                        change = probability[i][:, relevant, 4].mean(-1)
                        changed = np.flatnonzero(change[1:] > 0)
                        settled = int(changed[-1]+2) if len(changed) else 1
                        meta = dict(id=row['id'], correct=row['final']['correct'],
                            status=row['final']['status'], answer=row['final'].get('answer'),
                            reference_status=row['final'].get('reference_status'),
                            settled_pass=settled, relevant_positions=int(relevant.sum()),
                            numeric_template_group=row.get('numeric_template_group'))
                        metadata.append(meta)
                        motion.append(means)
                        entropy.append(ent)
                        changes.append(change)
                        final_ids.append(tokens[i, -1, relevant].tolist())
                if len(metadata) % 1000 < len(records):
                    print('EXTRACTED', task, condition, len(metadata), flush=True)
            ids = [r['id'] for r in metadata]
            if len(ids) != len(set(ids)):
                raise RuntimeError('Duplicate independent input IDs')
            expected = protocol['count'] if condition == 'baseline' else protocol['paired_count']
            if len(ids) != expected:
                raise RuntimeError(f'Incomplete cohort: {task}, {condition}, {len(ids)}')
            movement = np.asarray(motion, dtype=np.float32)
            entropy = np.asarray(entropy, dtype=np.float32)
            changes = np.asarray(changes, dtype=np.float32)
            np.savez_compressed(archive/f'{task}_{condition}_core.npz', movement=movement,
                                entropy=entropy, token_changes=changes)
            (archive/f'{task}_{condition}_metadata.json').write_text(json.dumps(metadata))
            labels = np.array([r['correct'] for r in metadata], dtype=object)
            known = np.array([v is not None for v in labels])
            score = np.array([v is True for v in labels])
            lower, upper = bootstrap(score[known])
            accuracy.append(dict(task=task, condition=condition, n=len(metadata), known=int(known.sum()),
                correct=int(score.sum()), accuracy=float(score[known].mean()), ci_low=lower, ci_high=upper,
                label_kind='synthetic_reference_agreement' if task=='math' else 'verified_solution',
                steps=movement.shape[1]))
            runtime.append(dict(task=task, condition=condition, samples=len(metadata),
                measured_batch_seconds=seconds, first_batch_unix=first_timestamp, last_batch_unix=last_timestamp))
            for group, selected in [('all', np.ones(len(labels), bool)), ('correct', score & known), ('wrong', ~score & known)]:
                if not selected.any():
                    continue
                for scope, scope_name in enumerate(['generated_window', 'task_relevant']):
                    for point, name in enumerate(names):
                        values = movement[selected, :, point, scope].astype(float)
                        for step in range(1, values.shape[1]):
                            x = values[:, step]
                            curves.append(dict(task=task, condition=condition, group=group, scope=scope_name,
                                point=name, step=step+1, n=len(x), mean=float(x.mean()),
                                median=float(np.median(x)), p10=float(np.quantile(x,.1)),
                                p90=float(np.quantile(x,.9)), se=float(x.std(ddof=1)/np.sqrt(len(x)))))
                        last = values[:, -1]
                        low, high = bootstrap(last)
                        final_stats.append(dict(task=task, condition=condition, group=group, scope=scope_name,
                            point=name, n=len(last), mean=float(last.mean()), median=float(np.median(last)),
                            ci_low=low, ci_high=high))
            for i, row in enumerate(metadata):
                cases_table.append(dict(task=task, condition=condition, id=row['id'], correct=row['correct'],
                    status=row['status'], settled_pass=row['settled_pass'], relevant_positions=row['relevant_positions'],
                    final_carry_movement=float(movement[i,-1,-1,1]),
                    final_middle_movement=float(movement[i,-1,1,1]),
                    final_lastblock_movement=float(movement[i,-1,2,1]),
                    final_entropy=float(entropy[i,-1,1]),
                    final_token_change=float(changes[i,-1])))
            conditions[condition] = dict(metadata=metadata, labels=labels, final_ids=final_ids)
        base = {r['id']:(i,r) for i,r in enumerate(conditions['baseline']['metadata'])}
        for condition in ['double_budget', 'independent_prior']:
            differences, base_scores, new_scores, unchanged = [], [], [], []
            rescued = lost = 0
            for j,row in enumerate(conditions[condition]['metadata']):
                i, original = base[row['id']]
                if original['correct'] is None or row['correct'] is None:
                    continue
                a,b = int(original['correct']),int(row['correct'])
                rescued += b>a; lost += a>b
                differences.append(b-a);base_scores.append(a);new_scores.append(b)
                unchanged.append(conditions['baseline']['final_ids'][i] == conditions[condition]['final_ids'][j])
            low,high = bootstrap(differences)
            paired.append(dict(task=task, condition=condition, n=len(differences),
                baseline_accuracy=float(np.mean(base_scores)), accuracy=float(np.mean(new_scores)),
                difference=float(np.mean(differences)),ci_low=low,ci_high=high,
                rescued=int(rescued),lost=int(lost),same_final_tokens=float(np.mean(unchanged))))
        print('CORE_COMPLETED', task, flush=True)
    for name, rows in [('accuracy',accuracy),('paired_outcomes',paired),('final_movement',final_stats),
                       ('per_problem',cases_table),('movement_curves',curves),('runtime',runtime)]:
        write_csv(final/(name+'.csv'),rows)
    (final/'core_complete.json').write_text(json.dumps(dict(completed=time.time(),task_count=3)))


if __name__=='__main__':
    main()
