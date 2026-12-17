"""Full-width distances, explicit clock matching and held-out warp candidates."""

import numpy as np

from law_refinement.interpretability.clock import alignment_costs, clock_window


def candidates(protocol):
    return [('same_clock', 0.), ('same_pass', 0.)] + [
        ('shift', float(v)) for v in protocol['shift_grid']] + [
        ('power', float(v)) for v in protocol['power_grid']]


def mapping(times, target_times, kind, parameter, indices):
    low, high = max(times.min(), target_times.min()), min(times.max(), target_times.max())
    t = times[indices]
    if kind == 'same_pass':
        return target_times[np.minimum(indices, len(target_times)-1)], 0.
    if kind == 'same_clock':
        mapped = t
    elif kind == 'shift':
        mapped = t + parameter
    elif kind == 'power':
        mapped = low+(high-low)*np.clip((t-low)/(high-low), 0, 1)**parameter
    else:
        raise ValueError(kind)
    clipped = np.clip(mapped, low, high)
    return clipped, float(np.mean(clipped != mapped))


def evaluate_surface(matrix, times, target_times, protocol):
    times, target_times = np.asarray(times), np.asarray(target_times)
    indices = clock_window(times, target_times, protocol['primary_window'])
    targets, clipping = [], []
    for kind, parameter in candidates(protocol):
        target, fraction = mapping(times, target_times, kind, parameter, indices)
        targets.append(target); clipping.append(fraction)
    costs = alignment_costs(matrix, indices, target_times, np.asarray(targets))
    chosen = matrix[indices]
    argmin = chosen.argmin(1)
    minimum = chosen.min(1)
    contrast = np.quantile(chosen, .9, axis=1)-minimum
    near = chosen <= minimum[:, None] + np.maximum(1e-8, .05*contrast[:, None])
    lower = np.array([target_times[row].min() for row in near])
    upper = np.array([target_times[row].max() for row in near])
    return dict(costs=costs, clipped=clipping, oracle=float(minimum.mean()),
                source_time=times[indices], best_time=target_times[argmin],
                near_low=lower, near_high=upper, row_contrast=contrast,
                oracle_profile=minimum)


def comparisons(configs):
    pairs = []
    for i, a in enumerate(configs):
        for b in configs[i+1:]:
            if a['seed_offset'] != b['seed_offset']:
                if a['steps'] == b['steps'] == 64 and a['temperature'] == b['temperature'] == 1:
                    pairs.append((a, b, 'initial_seed'))
            elif a['temperature'] == b['temperature'] or a['steps'] == b['steps']:
                pairs.append((a, b, 'budget' if a['temperature'] == b['temperature'] else 'temperature'))
    return pairs


def configs(protocol):
    result = [dict(name=f'n{n}_t{t:g}', steps=n, temperature=t, seed_offset=0)
              for n in protocol['steps'] for t in protocol['temperatures']]
    result.append(dict(name='n64_t1_newseed', steps=64, temperature=1., seed_offset=100000000))
    return result


