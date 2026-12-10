"""Full-width distances, explicit clock matching and held-out warp candidates."""

import numpy as np


def distances(a, b):
    """Time x position x coordinate; stable pair distances, no low-dim projection."""
    x = np.asarray(a, dtype=np.float64).reshape(len(a), -1)
    y = np.asarray(b, dtype=np.float64).reshape(len(b), -1)
    xx = np.einsum('ij,ij->i', x, x)
    yy = np.einsum('ij,ij->i', y, y)
    dot = x @ y.T
    squared = np.maximum(xx[:, None] + yy[None, :] - 2*dot, 0)
    # Cancellation can hide tiny differences. Recompute close pairs directly.
    close = squared < 1e-10*np.maximum(xx[:, None] + yy[None, :], 1e-30)
    for i in np.flatnonzero(close.any(1)):
        indices = np.flatnonzero(close[i])
        squared[i, indices] = np.square(y[indices] - x[i]).sum(1)
    euclidean = np.sqrt(squared) / np.maximum((np.sqrt(xx[:, None])+np.sqrt(yy[None, :]))/2, 1e-30)
    cosine = 1-np.clip(dot/np.maximum(np.sqrt(xx[:, None]*yy[None, :]), 1e-30), -1, 1)
    cosine[close] = np.clip(squared[close]/np.maximum(
        2*np.sqrt((xx[:, None]*yy[None, :])[close]), 1e-30) -
        ((np.sqrt(xx)[:, None]-np.sqrt(yy)[None, :])**2)[close]/np.maximum(
        2*np.sqrt((xx[:, None]*yy[None, :])[close]), 1e-30), 0, 2)
    return {'relative_l2': euclidean, 'cosine': cosine}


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
    low = max(protocol['primary_window'][0], times.min(), target_times.min())
    high = min(protocol['primary_window'][1], times.max(), target_times.max())
    indices = np.flatnonzero((times >= low) & (times <= high))
    if not len(indices):
        raise ValueError('No shared primary clock window')
    targets, clipping = [], []
    for kind, parameter in candidates(protocol):
        target, fraction = mapping(times, target_times, kind, parameter, indices)
        targets.append(target); clipping.append(fraction)
    targets=np.asarray(targets)
    ascending=target_times[::-1]
    right=np.clip(np.searchsorted(ascending,targets,side='right'),1,len(ascending)-1)
    left=right-1
    weight=np.clip((targets-ascending[left])/(ascending[right]-ascending[left]),0,1)
    reversed_matrix=matrix[:,::-1]
    values=reversed_matrix[indices[None,:],left]*(1-weight)+reversed_matrix[indices[None,:],right]*weight
    costs=values.mean(1)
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


def group_split(row, salt):
    import hashlib
    group = row.get('numeric_template_group', row['id'])
    value = hashlib.sha256((salt+str(group)).encode()).digest()[0]
    return 'discovery' if value < 128 else 'confirmation'
