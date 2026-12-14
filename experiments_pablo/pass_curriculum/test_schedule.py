import math
import random
import unittest

from schedule import REFERENCES, build_schedule, draw_with_quota, first_pass_curve, loop_probabilities


class ScheduleTests(unittest.TestCase):
    def test_exact_budgets_and_first_pass_curve(self):
        horizons = {'sudoku': (15385, 13733), 'maze': (80000, 71860)}
        for task, reference in REFERENCES.items():
            for variant in range(1, 5):
                with self.subTest(task=task, variant=variant):
                    passes, summary = build_schedule(task, variant, seed=1)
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


if __name__ == '__main__':
    unittest.main()
