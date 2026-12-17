"""CPU checks of settled_detection's search on generated runs: every pair of cutoffs tried by brute force."""

from fractions import Fraction
from itertools import product
import unittest

import numpy as np
from scipy.special import expit, log_softmax

from law_refinement.adaptive_stopping import settled_detection as sd
from law_refinement.adaptive_stopping.p2_cutoffs import replay_actions, tighten_accuracy_pair
from law_refinement.adaptive_stopping.p2_heads import OPTIONS, ROUTES
from law_refinement.adaptive_stopping.p2_rows import BINARY_HEADS
from law_refinement.adaptive_stopping.replay_rules import RunGrid, first_hit


def random_grids(rng, shapes=((3, 0.5, 7), (5, 1.0, 9)), levels=4):
    grids = []
    for N, T, runs in shapes:
        z = rng.integers(-levels, levels + 1, (runs, N, 2)).astype(float)
        z[rng.random(z.shape) < 0.1] = -np.inf  # a disabled score never fires
        wrong = rng.random((runs, N)) < 0.5
        grids.append(RunGrid(N, T, np.arange(1, N + 1), wrong, z[..., 0], z[..., 1]))
    return grids


def every_cutoff(grids, field):
    values = np.unique(np.concatenate([getattr(g, field).ravel() for g in grids]))
    return [np.inf, *np.nextafter(values[values > -np.inf], -np.inf), -np.inf]


def exhaustive(grids):
    """Every pair of cutoffs: (correct answers, passes saved), by a loop over runs and passes."""
    points = []
    for done_cut, doomed_cut in product(every_cutoff(grids, 'done_scores'), every_cutoff(grids, 'doomed_scores')):
        correct = saved = 0
        for g in grids:
            for i in range(g.runs):
                stop = len(g.passes) - 1
                for k in range(len(g.passes)):
                    if g.done_scores[i, k] > done_cut or g.doomed_scores[i, k] > doomed_cut:
                        stop = k
                        break
                correct += not g.wrong[i, stop]
                saved += g.N - g.passes[stop]
        points.append((correct, saved))
    return np.array(points)


def most_saved(points, runs):
    """For every k, the most passes saved with at least k correct answers (-1 when none)."""
    out = np.full(runs + 1, -1)
    for k in range(runs + 1):
        within = points[points[:, 0] >= k, 1]
        out[k] = within.max() if within.size else -1
    return out


def stair_most_saved(correct, saved, runs):
    return most_saved(np.c_[correct, saved], runs)


def random_rows(rng, shapes=((3, 0.5, 4), (4, 1.0, 5)), folds=3):
    """Score rows of every configuration (logits, and the 3 cases' log-probabilities) for generated runs, with each
    setting's grid and rows (settled_detection.layout's form), and a fold per run (every fold in every setting). A run
    is right or wrong at random until a random pass, then settles on its final answer, right for about 3 in 4."""
    settings, start, fold = [], 0, []
    for N, T, runs in shapes:
        wrong = rng.random((runs, N)) < 0.5  # until each run settles on its final answer, mostly right
        settled = np.arange(N) >= rng.integers(0, N + 1, (runs, 1))
        wrong = np.where(settled, (rng.random((runs, 1)) < 0.25), wrong)
        at = start + np.arange(runs * N).reshape(runs, N)
        settings.append((RunGrid(N, T, np.arange(1, N + 1), wrong, None, None), at))
        fold.append(np.repeat(rng.permutation(np.arange(runs) % folds), N))
        start += runs * N
    shape = (start, len(ROUTES), len(OPTIONS), 3)
    rows = dict(W=np.concatenate([g.wrong.ravel() for g, _ in settings]).astype(float), fold=np.concatenate(fold),
                binary=rng.normal(0, 2, shape), cases=log_softmax(rng.normal(0, 2, shape), axis=-1))
    return settings, rows


def reference_cv_area(grids, folds, ends, lowest):
    """The cross-validated area above the floor by loops: each fold's corners from pair_staircase on the other folds
    (tested against every pair of cutoffs above), kept from `lowest` % of their correct answers up, tightened one by
    one (tighten_accuracy_pair) and replayed on the fold (replay); at each share, as exact fractions, each fold's
    corner saving the most passes on its training runs with at least that share, summed over the folds."""
    parts = []
    for k in sorted(set(np.concatenate(folds))):
        train = [RunGrid(g.N, g.T, g.passes, g.wrong[f != k], g.done_scores[f != k], g.doomed_scores[f != k])
                 for g, f in zip(grids, folds)]
        test = [RunGrid(g.N, g.T, g.passes, g.wrong[f == k], g.done_scores[f == k], g.doomed_scores[f == k])
                for g, f in zip(grids, folds)]
        full = sum(int((~g.wrong[:, -1]).sum()) for g in train)
        cuts, a, b, correct, saved = sd.pair_staircase(train)
        corners = []
        for i in range(len(a)):
            share = Fraction(int(correct[i]), full)
            if 100 * share >= lowest:
                tight = tighten_accuracy_pair(train, (cuts[0][a[i]], cuts[1][b[i]]))
                corners.append((share, int(saved[i]), tuple(np.sum([sd.replay(g, *tight) for g in test], axis=0))))
        parts.append((corners, (sum(int((~g.wrong[:, -1]).sum()) for g in test), 0)))
    shares = sorted({share for corners, _ in parts for share, _, _ in corners}, reverse=True)
    correct, saved = [], []
    for t in shares:
        points = [max(((s, p) for share, s, p in corners if share >= t), default=(-1, never))[1]
                  for corners, never in parts]
        correct.append(sum(p[0] for p in points))
        saved.append(sum(p[1] for p in points))
    return sd.area_of(correct, saved, ends)


class SearchTests(unittest.TestCase):
    def test_pair_staircase_matches_exhaustive(self):
        rng = np.random.default_rng(20261209)
        for trial in range(30):
            grids = random_grids(rng)
            runs = sum(g.runs for g in grids)
            expected = most_saved(exhaustive(grids), runs)
            for outer in (0, 1):
                cuts, a, b, correct, saved = sd.pair_staircase(grids, block=3, outer=outer)
                self.assertTrue(np.all(np.diff(correct) < 0) and np.all(np.diff(saved) > 0))
                np.testing.assert_array_equal(stair_most_saved(correct, saved, runs), expected)
                for i, j, k, s in zip(a, b, correct, saved, strict=True):
                    got = np.sum([sd.replay(g, cuts[0][i], cuts[1][j]) for g in grids], axis=0)
                    self.assertEqual(tuple(got), (k, s))
                    tight = sd.tightened(grids, cuts[0][i], cuts[1][j], k, s)  # raises if the replay moves
                    self.assertTrue(tight[0] >= cuts[0][i] and tight[1] >= cuts[1][j])

    def test_search_over_pairs_takes_the_best_pair_at_every_target(self):
        rng = np.random.default_rng(7)
        for _ in range(10):
            sets = {p: random_grids(rng) for p in range(3)}
            for grids in sets.values():  # the same runs and labels, other scores
                for g, first in zip(grids, sets[0], strict=True):
                    g.wrong[:] = first.wrong
            runs = sum(g.runs for g in sets[0])
            expected = np.max([most_saved(exhaustive(g), runs) for g in sets.values()], axis=0)
            stair = sd.search(sets)
            np.testing.assert_array_equal(stair_most_saved(stair['correct'], stair['saved'], runs), expected)
            for p, done, doomed, k, s in zip(*(stair[key] for key in ('pair', 'done', 'doomed', 'correct', 'saved')),
                                             strict=True):
                got = np.sum([sd.replay(g, done, doomed) for g in sets[p]], axis=0)
                self.assertEqual(tuple(got), (k, s))

    def test_per_setting_combination_matches_exhaustive(self):
        rng = np.random.default_rng(11)
        for _ in range(10):
            shapes = ((3, 0.5, 4), (4, 1.0, 5), (2, 0.1, 3))
            sets = {p: random_grids(rng, shapes, levels=2) for p in range(2)}
            stairs, points = [], []
            for s in range(len(shapes)):
                stair = sd.search({p: [grids[s]] for p, grids in sets.items()})
                stairs.append(stair)
                points.append(list(zip(stair['correct'], stair['saved'])))
            runs = sum(shape[2] for shape in shapes)
            combos = np.array([np.sum(c, axis=0) for c in product(*points)])
            expected = most_saved(combos, runs)
            picks, correct, saved = sd.combine_settings(stairs)
            np.testing.assert_array_equal(stair_most_saved(correct, saved, runs), expected)
            for row, k, s in zip(picks, correct, saved, strict=True):
                total = [(stairs[i]['correct'][p], stairs[i]['saved'][p]) for i, p in enumerate(row)]
                self.assertEqual(tuple(np.sum(total, axis=0)), (k, s))

    def test_replay_matches_replay_actions(self):
        rng = np.random.default_rng(3)
        for g in random_grids(rng, ((6, 1.0, 40),)):
            for done_cut, doomed_cut in product((np.inf, 1.5, -0.5), (np.inf, 0.5, -2.5)):
                expected = replay_actions(g, done_cut, doomed_cut)
                self.assertEqual(sd.replay(g, done_cut, doomed_cut),
                                 (expected['replay_correct'], expected['passes_saved']))

    def test_stop_passes_match_first_hits(self):
        rng = np.random.default_rng(5)
        for g in random_grids(rng, ((6, 1.0, 40), (4, 0.5, 25))):
            pairs = list(product((np.inf, 1.5, -0.5, -10.0), (np.inf, 0.5, -2.5)))
            stop = sd.stop_passes(g, np.array([d for d, _ in pairs]), np.array([m for _, m in pairs]))
            for (done_cut, doomed_cut), got in zip(pairs, stop, strict=True):
                expected = np.minimum(np.minimum(first_hit(g.done_scores, done_cut),
                                                 first_hit(g.doomed_scores, doomed_cut)), len(g.passes) - 1)
                np.testing.assert_array_equal(got, expected)

    def test_area_above_the_floor(self):
        area = sd.area_above
        self.assertAlmostEqual(area(np.array([0, 60, 60, 100.]), np.array([100, 100, 50, 40.])), 60)
        self.assertAlmostEqual(area(np.array([0, 50, 100.]), np.array([100, 100, 90.])), 62.5)
        self.assertAlmostEqual(area(np.array([0, 100.]), np.array([110, 110.])), 100)  # above 100% counts as 100%
        self.assertAlmostEqual(area(np.array([0, 60, 50, 100.]), np.array([100, 100, 100, 100.])), 100)
        rng = np.random.default_rng(9)
        for _ in range(20):  # against a fine sum along random piecewise-linear curves
            x = np.r_[0, np.sort(rng.uniform(0, 100, 6)), 100]
            y = np.r_[101, np.sort(rng.uniform(85, 102, 6))[::-1], 80]
            fine = np.linspace(0, 100, 200001)
            clipped = np.clip(np.interp(fine, x, y), sd.FLOOR, 100) - sd.FLOOR
            self.assertAlmostEqual(area(x, y), np.trapz(clipped, fine) / (100 - sd.FLOOR), places=4)

    def test_first_reach(self):
        monotone = sd.first_reach(np.array([[0, 40, 100.]]), np.array([[100, 98, 60.]]), np.array([0, 20, 70, 100]))
        np.testing.assert_allclose(monotone[0], np.interp([0, 20, 70, 100], [0, 40, 100], [100, 98, 60]))
        back = sd.first_reach(np.array([[0, 60, 50, 90.]]), np.array([[100, 90, 95, 80.]]), np.array([55, 70, 95]))
        np.testing.assert_allclose(back[0], [100 - 10 * 55 / 60, 95 + (80 - 95) * (70 - 50) / 40, np.nan])

    def test_oracle_matches_brute_force(self):
        rng = np.random.default_rng(13)
        for _ in range(30):
            grids = random_grids(rng, ((3, 0.5, 5), (4, 1.0, 5)))
            problems = [rng.permutation(5) for _ in grids]  # each problem once per setting
            options = sd.oracle_options(grids, problems)
            for weights in (np.ones(5), rng.integers(0, 4, 5).astype(float)):
                # every run's every stop, its copies counted, by dynamic programming over the runs
                best = {0: 0.0}
                for g, p in zip(grids, problems, strict=True):
                    for i in range(g.runs):
                        for _ in range(int(weights[p[i]])):
                            step = {}
                            for k, saved in best.items():
                                for j in range(len(g.passes)):
                                    key = k + (not g.wrong[i, j])
                                    step[key] = max(step.get(key, -1), saved + g.N - g.passes[j])
                            best = step
                top = max(best)
                at_least = {k: max(v for c, v in best.items() if c >= k) for k in range(top + 1)}
                steps = sd.oracle_steps(options, weights)
                for k in range(top + 2):
                    got = sd.oracle_saved_at(*steps, np.array([k]))[0]
                    if k > top:
                        self.assertTrue(np.isnan(got))
                    else:
                        self.assertAlmostEqual(got, at_least[k])
                correct, saved = sd.oracle_points(*steps)
                self.assertEqual(correct[0, 0], top)
                for c, s in zip(correct[0], saved[0]):  # every point of the curve is reachable and on the frontier
                    self.assertLessEqual(s, at_least[int(c)] + 1e-9)


def between(values, quantiles):
    """Cutoffs halfway between neighboring sorted values, away from every value."""
    v = np.unique(values)
    i = (np.asarray(quantiles) * (len(v) - 2)).astype(int)
    return (v[i] + v[i + 1]) / 2


class LearnedRuleTests(unittest.TestCase):
    def test_rule_scores_fire_as_the_rules_read(self):
        rng = np.random.default_rng(17)
        _, rows = random_rows(rng)
        a, b = (3, 1), (8, 0)  # (route, option) of the first and second head

        def p(config, head):
            return expit(rows['binary'][:, config[0], config[1], BINARY_HEADS.index(head)])

        risk = p(a, 'W') * (1 - p(b, 'F_given_W'))  # Chain: stop when p(W) (1 - p(F | W)) < cutoff
        done, doomed = sd.rule_scores(rows, 'chain_risk', (a, b))
        self.assertTrue(np.isneginf(doomed).all())
        for c in between(risk, (0.1, 0.5, 0.9)):
            np.testing.assert_array_equal(done > -np.log(c), risk < c)
        risk = np.exp(rows['cases'][:, b[0], b[1], 2])  # 3 cases: p(wrong now, ends right) < cutoff
        done, doomed = sd.rule_scores(rows, 'cases_risk', (b,))
        self.assertTrue(np.isneginf(doomed).all())
        for c in between(risk, (0.1, 0.5, 0.9)):
            np.testing.assert_array_equal(done > -np.log(c), risk < c)
        done, doomed = sd.rule_scores(rows, 'or_rule', (a, b))  # p(W) < cutoff 1 or p(W) p(F) > cutoff 2
        for t in between(p(a, 'W'), (0.1, 0.5, 0.9)):
            np.testing.assert_array_equal(done > -np.log(t / (1 - t)), p(a, 'W') < t)
        product_ = p(a, 'W') * p(b, 'F')
        for t in between(product_, (0.1, 0.5, 0.9)):
            np.testing.assert_array_equal(doomed > np.log(t), product_ > t)

    def test_cutoff_probabilities_bound_what_the_flags_read(self):
        rng = np.random.default_rng(29)
        _, rows = random_rows(rng)
        a, b = (3, 1), (8, 0)

        def p(config, head):
            return expit(rows['binary'][:, config[0], config[1], BINARY_HEADS.index(head)])

        read = {'chain_risk': ((a, b), (p(a, 'W') * (1 - p(b, 'F_given_W')),)),
                'cases_risk': ((b,), (np.exp(rows['cases'][:, b[0], b[1], 2]),)),
                'or_rule': ((a, b), (p(a, 'W'), p(a, 'W') * p(b, 'F')))}
        for rule, (combination, probabilities) in read.items():
            done, doomed = sd.rule_scores(rows, rule, combination)
            done_cuts = np.r_[between(done, (0.1, 0.5, 0.9)), np.inf]  # the last: the flag is off
            doomed_cuts = np.r_[between(doomed, (0.1, 0.5, 0.9)), np.inf] if rule == 'or_rule' else np.full(4, np.inf)
            bounds = sd.cutoff_probabilities(rule, done_cuts, doomed_cuts)
            self.assertEqual(len(bounds), len(sd.STOPS_WHEN[rule]))
            for k in range(4):
                np.testing.assert_array_equal(done > done_cuts[k], probabilities[0] < bounds[0][k])
                if rule == 'or_rule':
                    np.testing.assert_array_equal(doomed > doomed_cuts[k], probabilities[1] > bounds[1][k])

    def test_tightened_many_matches_tighten_accuracy_pair(self):
        rng = np.random.default_rng(23)
        for _ in range(10):
            grids = random_grids(rng)
            pairs = list(product(every_cutoff(grids, 'done_scores'), every_cutoff(grids, 'doomed_scores')))
            done, doomed = (np.array(v) for v in zip(*pairs))
            got = sd.tightened_many(grids, done, doomed)
            for i, pair in enumerate(pairs):
                self.assertEqual((got[0][i], got[1][i]), tighten_accuracy_pair(grids, pair))
            correct, saved = sd.replayed_many(grids, done, doomed)
            for i, pair in enumerate(pairs):
                self.assertEqual((correct[i], saved[i]), tuple(np.sum([sd.replay(g, *pair) for g in grids], axis=0)))

    def test_cross_validated_areas_against_a_reference(self):
        rng = np.random.default_rng(19)
        settings, rows = random_rows(rng, shapes=((4, 0.5, 30), (6, 1.0, 36)))
        ends = sd.ends_of(settings)
        flat = [RunGrid(g.N, g.T, g.passes, g.wrong, np.zeros(g.wrong.shape), np.zeros(g.wrong.shape))
                for g, _ in settings]  # the curve's ends: no stop, and every run stopped at its first pass
        self.assertEqual((ends['full'], 0), tuple(np.sum([sd.replay(g, np.inf, np.inf) for g in flat], axis=0)))
        self.assertEqual((ends['first'], ends['stop_all']), tuple(np.sum([sd.replay(g, -1, -1) for g in flat], axis=0)))
        self.assertEqual(ends['budget'], sum(g.runs * g.N for g in flat))
        score_rows = sd.score_rows
        sd.score_rows = lambda task, split: (settings, rows, None)
        try:
            folds = sd.run_folds('generated')
            for f, (g, at) in zip(folds, settings):
                np.testing.assert_array_equal(f, rows['fold'][at[:, 0]])
            for rule, heads in sd.LEARNED.items():
                combinations, areas, lowest = sd.combination_areas('generated', rule)
                expected = list(product(sd.CONFIGS, repeat=len(heads)))
                np.testing.assert_array_equal(combinations, np.array(expected))
                self.assertGreater(np.ptp(areas), 1)  # the runs tell the combinations apart
                dropped = 0
                for i in (*rng.choice(len(expected), 3, replace=False), int(np.argmax(areas))):
                    grids = sd.grids_with(settings, *sd.rule_scores(rows, rule, expected[i]))
                    self.assertAlmostEqual(areas[i], reference_cv_area(grids, folds, ends, sd.CV_LOWEST), places=9)
                    correct, saved, full = sd.cv_points(grids, folds, lowest=0)  # every target
                    self.assertEqual(full, ends['full'])
                    self.assertAlmostEqual(sd.area_of(correct, saved, ends), reference_cv_area(grids, folds, ends, 0),
                                           places=9)
                    self.assertAlmostEqual(lowest[i], 100 * sd.cv_points(grids, folds)[0][-1] / ends['full'])
                    dropped += len(correct) - len(sd.cv_points(grids, folds)[0])
                self.assertGreater(dropped, 0)  # CV_LOWEST leaves targets out
        finally:
            sd.score_rows = score_rows


if __name__ == '__main__':
    unittest.main()
