"""Summarize the paired causal probe and the held-out sampler comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / '.cache' / 'clock_calibration_20261214'
RAW = ROOT / 'raw_data' / 'sudoku-hard'
TAG = 'clock_calibration_20261214_'


def paired_interval(delta, denominator=None):
    delta = np.asarray(delta, dtype=np.float64)
    rows = np.random.default_rng(1412).integers(0, len(delta), size=(10_000, len(delta)))
    draws = delta[rows].mean(axis=-1)
    estimate = delta.mean()
    if denominator is not None:
        assert np.all(denominator[rows].sum(axis=-1) > 0)
        draws /= denominator[rows].mean(axis=-1)
        estimate /= denominator.mean()
    return {'mean': float(estimate), 'ci95': np.quantile(draws, [.025, .975]).tolist()}


def paired_accuracy(base, changed):
    return {
        'base': int(base.sum()), 'changed': int(changed.sum()), 'n': len(base),
        'gains': int((changed & ~base).sum()), 'losses': int((base & ~changed).sum()),
        **paired_interval(changed.astype(float) - base.astype(float)),
    }


def first_stable(correct):
    stable = np.logical_and.accumulate(correct[:, ::-1], axis=1)[:, ::-1]
    return np.where(stable.any(axis=1), stable.argmax(axis=1) + 1, correct.shape[1] + 1)


def leads(base, changed, t):
    base_step = first_stable(base)
    changed_step = first_stable(changed)
    output = {}
    for group, include in (('both_solved', base[:, -1] & changed[:, -1]),
                           ('both_solved_either_after_pass_8', base[:, -1] & changed[:, -1]
                            & ((base_step > 8) | (changed_step > 8)))):
        delta = base_step[include] - changed_step[include]
        earlier = delta > 0
        output[group] = {'n': len(delta), 'earlier': int(earlier.sum()),
                         'later': int((delta < 0).sum()), 'same': int((delta == 0).sum())}
        if len(delta):
            dt = t[changed_step[include] - 1] - t[base_step[include] - 1]
            output[group].update({'clock_lead': paired_interval(dt),
                                  'median_lead_in_passes': float(np.median(delta))})
            if np.any(delta):
                output[group]['mean_lead_in_passes_if_shifted'] = float(delta[delta != 0].mean())
    return output


def mechanism(path):
    data = np.load(path)
    m, prior, p, t = (data[key] for key in ('metrics', 'inputs', 'passes', 't'))
    names = data['statistic'].tolist()
    mass, ce, wrong_mass, n_wrong, tv, correct = (names.index(key) for key in
                                                   ('mass', 'ce', 'wrong_mass_sum', 'n_wrong', 'tv', 'correct'))
    geometric = {key: names.index(key) for key in ('embedding_move', 'embedding_gain') if key in names}
    release, mix, carry = range(len(data['arm']))
    assert np.array_equal(m[..., release, n_wrong], m[..., carry, n_wrong])
    summaries = {}
    for d, domain in enumerate(data['domain']):
        windows = {}
        for name, keep in (('early', p <= 8), ('late', p > 8), ('all', p > 0)):
            x = m[:, keep, d]
            excess = x[:, :, mix, mass] - x[:, :, carry, mass]
            wrong_mass_change = x[:, :, mix, wrong_mass] - x[:, :, carry, wrong_mass]
            windows[name] = {
                'mix_minus_carry_mass': paired_interval(excess.mean(axis=1)),
                'puzzle_mass_effect_quantiles': np.quantile(excess.mean(axis=1), [.05, .50, .95]).tolist(),
                'mix_minus_carry_on_wrong_cells': paired_interval(wrong_mass_change.sum(1),
                                                                 x[:, :, mix, n_wrong].sum(1)),
                'mix_minus_carry_tv': paired_interval((x[:, :, mix, tv] - x[:, :, carry, tv]).mean(1)),
                'arm_tv': x[..., tv].mean(axis=(0, 1), dtype=np.float64).tolist(),
                'arm_mean_mass_progress': (x[..., mass] - prior[:, keep, d, None]).mean(
                    axis=(0, 1), dtype=np.float64).tolist(),
                'arm_ce': x[..., ce].mean(axis=(0, 1), dtype=np.float64).tolist(),
            }
            for key, j in geometric.items():
                windows[name][f'mix_minus_carry_{key}'] = paired_interval((x[:, :, mix, j] - x[:, :, carry, j]).mean(1))
        by_pass = (m[:, :, d, mix, mass] - m[:, :, d, carry, mass]).mean(axis=0, dtype=np.float64)
        windows['mix_minus_carry_mass_by_pass'] = dict(zip(p.tolist(), by_pass.tolist()))
        summaries[str(domain)] = windows

    x = m[:, :, 0]
    changed = data['mapped_clocks'][p - 1] < t[p - 1]
    fixed_schedule = {}
    if changed.any():
        clock_change = data['calibrated'][:, changed] - x[:, changed, release]
        excess = x[:, changed, mix, mass] - x[:, changed, carry, mass]
        target_reduction = np.maximum(excess.mean(0, dtype=np.float64), 0)
        measured_change = clock_change[..., mass].mean(0, dtype=np.float64)
        fixed_schedule = {
            'passes': p[changed].tolist(),
            'changed_mass': paired_interval(clock_change[..., mass].mean(1)),
            'changed_tv': paired_interval(clock_change[..., tv].mean(1)),
            'changed_exact': paired_interval(clock_change[..., correct].mean(1)),
            'mass_residual_after_correction': paired_interval((clock_change[..., mass] + excess).mean(1)),
            'rmse_linear': float(np.sqrt(np.mean(target_reduction**2))),
            'rmse_calibrated': float(np.sqrt(np.mean((measured_change + target_reduction)**2))),
        }
        for key, j in geometric.items():
            fixed_schedule[f'changed_{key}'] = paired_interval(clock_change[..., j].mean(1))
    acc, sample = data['accuracy'], data['sampled']
    return {
        'fit': str(data['fit_name']), 'm': len(m), 'probe_t': t[p - 1].tolist(), 'probe_passes': p.tolist(),
        'fixed_input': summaries, 'heldout_fixed_input_schedule': fixed_schedule,
        'rollout': {
            'release_sample': int(sample[:, release].sum()),
            'release_argmax': int(acc[:, -1, release].sum()),
            'carry_to_mix_sample': paired_accuracy(sample[:, carry], sample[:, mix]),
            'carry_to_mix_argmax': paired_accuracy(acc[:, -1, carry], acc[:, -1, mix]),
            'carry_to_mix_lead': leads(acc[:, :, carry], acc[:, :, mix], t),
            'exact_at_pass': {int(s): acc[:, s - 1].sum(axis=0).tolist() for s in (1, 2, 4, 8, 16, 32, 64)},
        },
    }


def schedule_info():
    data = np.load(WORK / 'calibration.npz')
    t, chosen = data['t'], data['chosen']
    i = np.arange(len(t))
    earlier = t - t[chosen]
    surface = data['surface'].mean(axis=0, dtype=np.float64)
    nominal, selected = surface[i, i], surface[i, chosen]
    mix, only = data['reference'].mean(axis=0, dtype=np.float64).T[1:]
    target = nominal - np.maximum(mix - only, 0)
    return {
        'passes_lower_t': int((earlier > 0).sum()), 'positive_target_passes': int((mix > only).sum()),
        'mean_t_reduction': float(earlier.mean()), 'max_t_reduction': float(earlier.max()),
        'max_at_pass': int(earlier.argmax() + 1),
        'rmse_linear': float(np.sqrt(np.mean((nominal[1:] - target[1:])**2))),
        'rmse_calibrated': float(np.sqrt(np.mean((selected[1:] - target[1:])**2))),
        'same_state_mean_mass_change': float((selected[1:] - nominal[1:]).mean()),
        'times': {s: [float(t[s - 1]), float(t[chosen[s - 1]])]
                  for s in (1, 2, 4, 8, 16, 24, 32, 48, 64)},
    }


def outgoing_mass(top_id, top_logp, rows):
    blank = np.array([row['puzzle_tokens'] for row in rows]) == 0
    truth = np.array([row['solution_tokens'] for row in rows])
    indices = (top_id == truth[:, None, :, None]).argmax(axis=-1)[..., None]
    assert np.array_equal(np.take_along_axis(top_id, indices, axis=-1)[..., 0],
                          np.broadcast_to(truth[:, None], top_id.shape[:-1]))
    p = np.exp(np.take_along_axis(top_logp, indices, axis=-1)[..., 0])
    return (p * blank[:, None]).sum(axis=-1) / blank.sum(axis=-1)[:, None]


def recordings():
    base, new = [RAW / (TAG + suffix) for suffix in ('linear', 'matched')]
    meta = [json.loads((folder / 'meta.json').read_text()) for folder in (base, new)]
    for field in ('model', 'seed', 'steps', 'temperature', 'batch_size', 'state_update', 'init', 'versions', 'machine'):
        assert meta[0][field] == meta[1][field], field
    old, custom = [np.load(folder / 'metrics.npz') for folder in (base, new)]
    start = [np.load(folder / 'step0.npz')['sample_id'] for folder in (base, new)]
    assert np.array_equal(*start)
    rows = [[json.loads(line) for line in (folder / 'problems.jsonl').read_text().splitlines()]
            for folder in (base, new)]
    problem_ids = [[row['dataset_index'] for row in group] for group in rows]
    assert problem_ids[0] == problem_ids[1] == list(range(128, 640))
    with np.load(base / 'topk.npz') as a, np.load(new / 'topk.npz') as b:
        ids = [a['topk_id'], b['topk_id']]
        logp = [a['topk_logp'], b['topk_logp']]
        assert np.array_equal(ids[0][:, 0], ids[1][:, 0])
        assert np.array_equal(logp[0][:, 0], logp[1][:, 0])
        mass = [outgoing_mass(tokens, probabilities, rows[0]) for tokens, probabilities in zip(ids, logp)]
    assert np.all(custom['t'] <= old['t']) and np.all(np.diff(custom['t']) <= 0)
    assert old['t'][0] == custom['t'][0] and old['t'][-1] == custom['t'][-1]
    blank = np.array([row['puzzle_tokens'] for row in rows[0]]) == 0
    tv = [(data['tv_prev'] * blank[:, None]).sum(axis=-1) / blank.sum(axis=-1)[:, None]
          for data in (old, custom)]
    scores = {'movement': {label: {
        'linear_and_calibrated_tv': [float(x[:, start:stop].mean()) for x in tv],
        'linear_and_calibrated_mass_progress': [float(np.diff(x, axis=1)[:, start - 1:stop - 1].mean())
                                                for x in mass],
    } for label, start, stop in (('early', 1, 8), ('late', 8, 64))}}
    for decoder in ('sample', 'argmax'):
        c0, c1 = (data[f'correct_{decoder}'].astype(bool) for data in (old, custom))
        scores[decoder] = paired_accuracy(c0[:, -1], c1[:, -1])
        scores[decoder]['correct_at_pass'] = {s: [int(c0[:, s - 1].sum()), int(c1[:, s - 1].sum())]
                                               for s in (1, 2, 4, 8, 16, 32, 64)}
        if decoder == 'argmax':
            # Both run 64 calls. This is a comparison in passes (the linear grid supplies the units).
            scores[decoder]['stability_in_passes'] = leads(c0, c1, old['t'])
    return scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measurement', nargs='+', default=['measurement', 'replication'])
    parser.add_argument('--no-recordings', action='store_true')
    args = parser.parse_args()
    result = {'schedule': schedule_info(),
              'mechanism': [mechanism(WORK / f'{name}.npz') for name in args.measurement]}
    if not args.no_recordings:
        result['sampling'] = recordings()
    print(json.dumps(result, indent=2))
