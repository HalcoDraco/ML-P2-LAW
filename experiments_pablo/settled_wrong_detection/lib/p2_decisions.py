"""Stage 15 (part 2): the cutoffs of the four ways to decide, chosen on A, and argmax beside the 3 cases.

PLAN_P2.md §5.12 and SKETCH_P2.md "Decisions". Each head comes from its own configuration chosen at stage 14 (the
lowest mean CV log-loss among its 20), and every score is computed from A's out-of-fold outputs at the chosen
candidates (stage 13's oof.npz). With u the heads' logits and log p the 3 cases' log-probabilities:

    Way        done score           doomed score                              fires when
    and        -u_W                 min(u_W, u_F)                             p(W) < tau_W; both p > 1 - tau_D
    product    -u_W                 ln sigma(u_W) + ln sigma(u_F)             p(W) p(F) > theta
    chain      -u_W                 ln sigma(u_W) + ln sigma(u_F|W)           p(W) p(F | W = 1) > theta
    cases      ln p(right now)      ln p(wrong now, ends wrong)               p(right now) > 1 - tau_W; p(...) > theta

Both cutoffs of a way are chosen one action at a time (Pablo's criterion of 2026-12-07, p2_cutoffs): done alone, with
doomed a no-op, saving the most passes with at most 1% of each setting's runs stopped while wrong now and ending right;
then doomed with that done cutoff fixed, saving the most passes with at most 10% of each setting's runs flagged while
right now or wrong now and ending right. Done wins a simultaneous hit. Argmax replays the 3-case head's argmax (done
where it is right now, doomed where it is wrong now and ends wrong; ties to the earlier class) on indicator scores and
cutoffs of 0.5. It is reported, never chosen.

data/p2/stage15/thresholds.json is written before B and C are read, with the hashes of stages 13 and 14, and never
overwritten. Part 1's reference keeps part 1's frozen heads and cutoffs (data/stage6/, data/stage7/); nothing of it is
chosen here. The first stage 15 (2026-12-06, part 1's joint search) is kept in data/p2/stage15_joint/.

Run from the repo root (a minute on one login CPU):
    .venv/bin/python -m experiments_pablo.settled_wrong_detection.lib.p2_decisions
"""

import json

import numpy as np
from scipy.special import expit, log_expit

from .features import pass_grid
from .p2_cutoffs import CRITERION, choose_per_action, replay_actions
from .p2_heads import STAGE13, STAGE14, config_outputs, read_stage13
from .p2_rows import BINARY_HEADS, HEADS, P2, sha256, write_json
from .replay_rules import RunGrid
from .run_recordings import CHUNKS, DATA


STAGE15 = P2 / 'stage15'
THRESHOLDS = STAGE15 / 'thresholds.json'
WAYS = ('and', 'product', 'chain', 'cases')
WAY_HEADS = {'and': ('W', 'F'), 'product': ('W', 'F'), 'chain': ('W', 'F_given_W'), 'cases': ('cases',)}


def way_scores(outputs, way):
    """Done and doomed scores of every row: outputs maps a head to its (n, 1) logits or (n, 3) log-probabilities."""
    if way == 'cases':
        logp = outputs['cases']
        return logp[:, 0], logp[:, 1]
    u_W = outputs['W'][:, 0]
    if way == 'and':
        doomed = np.minimum(u_W, outputs['F'][:, 0])
    elif way == 'product':
        doomed = log_expit(u_W) + log_expit(outputs['F'][:, 0])
    elif way == 'chain':
        doomed = log_expit(u_W) + log_expit(outputs['F_given_W'][:, 0])
    else:
        raise ValueError(way)
    return -u_W, doomed


def argmax_scores(outputs):
    """Indicator scores of the 3-case head's argmax: done where it is right now, doomed where wrong and ends wrong."""
    best = np.argmax(outputs['cases'], axis=1)
    return (best == 0).astype(np.float64), (best == 1).astype(np.float64)


def grids_of(index, W, F, weight, done, doomed):
    """replay_rules.RunGrid of each setting from per-row scores, with part 1's checks of the rows."""
    settings = sorted(set(zip(index['N'].tolist(), index['T'].tolist())))
    for N, T in settings:
        rows = (index['N'] == N) & (index['T'] == T)
        passes = pass_grid(N)
        shape = (-1, len(passes))
        ids = index['problem_id'][rows].reshape(shape)
        wrong = W[rows].reshape(shape).astype(bool)
        final = F[rows].reshape(shape).astype(bool)
        if (not np.all(index['pass_s'][rows].reshape(shape) == passes) or not np.all(ids == ids[:, :1])
                or not np.all(final == wrong[:, -1:]) or not np.allclose(weight[rows], 1 / len(passes))
                or not (np.isfinite(done[rows]).all() or np.isneginf(done[rows]).all())
                or np.isnan(doomed[rows]).any()):
            raise ValueError(f'invalid grid rows for N={N}, T={T:g}')
        yield RunGrid(int(N), float(T), passes, wrong, done[rows].reshape(shape), doomed[rows].reshape(shape))


def finite(c):
    return float(c) if np.isfinite(c) else None


def describe(way, cuts):
    """The cutoffs in the probabilities' units."""
    done, doomed = cuts
    if way == 'cases':
        out = dict(tau_W=finite(-np.expm1(done)) if np.isfinite(done) else None,
                   theta=finite(np.exp(doomed)) if np.isfinite(doomed) else None)
    else:
        out = dict(tau_W=finite(expit(-done)) if np.isfinite(done) else None)
        if way == 'and':
            out['tau_D'] = finite(expit(-doomed)) if np.isfinite(doomed) else None
        else:
            out['theta'] = finite(np.exp(doomed)) if np.isfinite(doomed) else None
    return out


def selected_outputs(oof, selected):
    """{head: outputs} of the configurations chosen at stage 14, from stage 13's out-of-fold outputs."""
    return {head: config_outputs(oof, selected[head]['route'], selected[head]['option'], head) for head in HEADS}


def choose_ways(oof, selected):
    """Every way's cutoffs, its replay of A and of done alone, and argmax's replay."""
    outputs = selected_outputs(oof, selected)
    index = {key: oof[key] for key in ('problem_id', 'pass_s', 'N', 'T')}
    out = {}
    for way in WAYS:
        done, doomed = way_scores(outputs, way)
        cuts, settings, alone = choose_per_action(list(grids_of(index, oof['W'], oof['F'], oof['weight'], done,
                                                                doomed)))
        out[way] = dict(heads={head: dict(route=selected[head]['route'], option=selected[head]['option'])
                               for head in WAY_HEADS[way]},
                        score_cutoffs=[finite(c) for c in cuts], **describe(way, cuts), settings=settings,
                        done_alone=alone)
    done, doomed = argmax_scores(outputs)
    grids = grids_of(index, oof['W'], oof['F'], oof['weight'], done, doomed)
    out['argmax'] = dict(heads=dict(cases=dict(route=selected['cases']['route'], option=selected['cases']['option'])),
                         score_cutoffs=[0.5, 0.5], settings=[replay_actions(g, 0.5, 0.5) for g in grids])
    return out


def cutoffs(entry):
    return [np.inf if c is None else c for c in entry['score_cutoffs']]


def main(*, part1_reference=True):
    if THRESHOLDS.exists():
        raise SystemExit(f'{THRESHOLDS} exists: the cutoffs were chosen already, before B and C were read')
    frozen = {}
    for task in CHUNKS:
        cv, oof = read_stage13(task)
        selected = json.loads((STAGE14 / task / 'selected.json').read_text())
        if selected['stage13_sha256'] != {name: sha256(STAGE13 / task / name) for name in ('cv.json', 'oof.npz')}:
            raise ValueError(f'{task}: stage 13 changed after stage 14')
        ways = choose_ways(oof, selected['heads'])
        frozen[task] = dict(criterion=CRITERION, ways=ways, stage13_sha256=selected['stage13_sha256'],
                            stage14_sha256={name: sha256(STAGE14 / task / name)
                                            for name in ('selected.json', 'models.joblib')})
        if part1_reference:
            frozen[task]['part1_reference'] = dict(stage7_sha256=sha256(DATA / 'stage7' / 'thresholds.json'))
        for way, entry in ways.items():
            saved = sum(s['passes_saved'] for s in entry['settings'])
            budget = sum(s['budgeted_passes'] for s in entry['settings'])
            flags = {rule: (sum(s[rule]['flags'] for s in entry['settings']),
                            sum(s[rule]['false_positives'] for s in entry['settings'])) for rule in ('done', 'doomed')}
            lost = sum(s['correct_lost'] for s in entry['settings'])
            print(f'{task} {way}: {saved / budget:.1%} of passes saved on A; done {flags["done"][0]} '
                  f'({flags["done"][1]} false), doomed {flags["doomed"][0]} ({flags["doomed"][1]} false), '
                  f'{lost} correct answers lost; '
                  + ', '.join(f'{k} {v:.6g}' for k, v in entry.items() if k in ('tau_W', 'tau_D', 'theta') and v),
                  flush=True)
    write_json(THRESHOLDS, frozen)
    print(f'Frozen: {THRESHOLDS} ({sha256(THRESHOLDS)})')


if __name__ == '__main__':
    main()
