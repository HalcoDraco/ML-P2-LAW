"""Tests of the pass curriculum: the schedules' budgets, the quota sampling, and the Hydra configs of the runs.

The config checks run train.py --compose in this process for both tasks and all four variants: CPU only, no
dataset, no training.
"""
import contextlib
import functools
import io
import math
import random
import sys
import unittest

import yaml

from law_refinement.paths import DATA_CACHE, OUTPUTS
from law_refinement.training.pass_curriculum import evaluate, train
from law_refinement.training.pass_curriculum.schedule import (
    REFERENCES, build_schedule, draw_with_quota, first_pass_curve, loop_probabilities)

# The budgets of the seed-1 runs: optimizer updates, updates per pass count M, compute in forward equivalents F.
BUDGETS = {
    ('sudoku', False): (15_385, {1: 1_539, 2: 13_846}, 60_001),
    ('sudoku', True): (13_733, {1: 1_539, 2: 7_366, 3: 3_048, 4: 1_780}, 60_001),
    ('maze', False): (80_000, {1: 20_000, 2: 60_000}, 300_000),
    ('maze', True): (71_860, {1: 20_000, 2: 28_207, 3: 14_746, 4: 8_907}, 300_000),
}


@functools.cache
def schedule(task, variant):
    return build_schedule(task, variant, seed=1)


class ScheduleTests(unittest.TestCase):
    def test_exact_budgets_and_first_pass_curve(self):
        horizons = {'sudoku': (15385, 13733), 'maze': (80000, 71860)}
        for task, reference in REFERENCES.items():
            for variant in range(1, 5):
                with self.subTest(task=task, variant=variant):
                    passes, summary = schedule(task, variant)
                    steps = horizons[task][variant == 4]
                    self.assertEqual(len(passes), steps)
                    self.assertEqual(passes.count(1), reference.first_steps)
                    self.assertEqual(sum(m + 2 for m in passes), reference.compute)
                    self.assertLess(abs(summary['batch_weighted_forward_equivalents'] /
                                        summary['batch_weighted_reference_forward_equivalents'] - 1),
                                    0.0001)
                    self.assertNotEqual(passes[-1], 1)
                    if variant >= 3:
                        self.assertNotIn(1, passes[steps // 2:])
                    if variant == 4:
                        self.assertEqual(set(passes), {1, 2, 3, 4})
                    else:
                        self.assertEqual(set(passes), {1, 2})

                    curve = first_pass_curve(reference, variant, steps)
                    probabilities = [curve(i / (steps - 1)) for i in range(steps)]
                    self.assertAlmostEqual(math.fsum(probabilities), reference.first_steps, places=6)
                    self.assertTrue(all(0 <= p <= 1 for p in probabilities))
                    self.assertTrue(all(a >= b for a, b in zip(probabilities, probabilities[1:])))
                    self.assertEqual(curve(1), 0)
                    if variant == 2:
                        self.assertEqual(curve(0), 0.5)
                        self.assertEqual(curve(0.5), reference.first_share / 2)

    def test_budgets_of_the_runs(self):
        for task in REFERENCES:
            for variant in range(1, 5):
                with self.subTest(task=task, variant=variant):
                    updates, counts, compute = BUDGETS[task, variant == 4]
                    passes, summary = schedule(task, variant)
                    self.assertEqual(summary['updates'], updates)
                    self.assertEqual(summary['counts_by_pass'], counts)
                    self.assertEqual(summary['forward_equivalents'], compute)
                    self.assertEqual(len(passes), updates)

    def test_depth_probabilities(self):
        for u, expected in [(0, (1, 0, 0)), (0.5, (0.6, 0.3, 0.1)), (1, (1/3, 1/3, 1/3))]:
            for actual, target in zip(loop_probabilities(u), expected, strict=True):
                self.assertAlmostEqual(actual, target)

    def test_quota_sampling_keeps_certainties_and_uses_seed(self):
        probabilities = [0, 1] + [0.3] * 40
        first = draw_with_quota(probabilities, 13, random.Random(1))
        self.assertEqual(first, draw_with_quota(probabilities, 13, random.Random(1)))
        self.assertNotEqual(first, draw_with_quota(probabilities, 13, random.Random(2)))
        self.assertEqual(first[:2], [False, True])
        self.assertEqual(sum(first), 13)


class ConfigTests(unittest.TestCase):
    def compose(self, task, variant):
        """The resolved Hydra config printed by `train <task> <variant> <run folder> --compose`."""
        run = OUTPUTS / 'training' / 'pass_curriculum' / 'compose-test'
        argv, path = sys.argv[:], sys.path[:]
        stdout = io.StringIO()
        try:
            sys.argv = ['train', task, str(variant), str(run), '--compose']
            with contextlib.redirect_stdout(stdout):
                train.main()
        finally:
            sys.argv, sys.path[:] = argv, path
        self.assertFalse(run.exists(), 'composing must not create the run folder')
        return yaml.safe_load(stdout.getvalue()), run

    def test_compose_resolves_every_run(self):
        released = {'sudoku': ('ce', 1 / 180, 'tiny-loop'), 'maze': ('elbo', 1 / 800, 'maze-loop')}
        for task in REFERENCES:
            for variant in range(1, 5):
                with self.subTest(task=task, variant=variant):
                    config, run = self.compose(task, variant)
                    loss, dt, _ = released[task]
                    self.assertEqual(config['mode'], 'train')
                    self.assertEqual(config['trainer']['max_steps'], BUDGETS[task, variant == 4][0])
                    self.assertEqual(config['algo']['pass_count_probabilities'], [0.25] * 4)
                    self.assertEqual(config['algo']['loss'], loss)
                    self.assertAlmostEqual(config['algo']['dt'], dt)
                    self.assertEqual(config['algo']['pass_objective'], 'last_only')
                    self.assertEqual(config['loader']['batch_size'], 256)
                    self.assertEqual(config['seed'], 1)
                    self.assertEqual(config['data']['cache_dir'], str(DATA_CACHE))
                    self.assertEqual(config['checkpointing']['save_dir'], str(run / 'train'))
                    self.assertFalse(config['checkpointing']['resume_from_ckpt'])

    def test_evaluation_overrides(self):
        for task, steps, batch in [('sudoku', 180, 250), ('maze', 800, 125)]:
            with self.subTest(task=task):
                overrides = evaluate.evaluation_overrides(task, '/ckpt', '/out', steps, batch, '1.0', 1)
                keys = [item.split('=', 1)[0] for item in overrides]
                self.assertEqual(len(keys), len(set(keys)))
                for item in (f'mode={task}_eval', 'eval.checkpoint_path=/ckpt', f'sampler.steps={steps}',
                             'sampler.temperature_schedule=constant-1.0', f'loader.eval_batch_size={batch}',
                             f'{task}.batch_size={batch}', f'{task}.output_dir=/out', 'seed=1'):
                    self.assertIn(item, overrides)


if __name__ == '__main__':
    unittest.main()
