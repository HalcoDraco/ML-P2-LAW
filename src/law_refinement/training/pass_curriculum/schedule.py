"""Plan LAW optimizer updates with fixed first-pass and forward-equivalent budgets.

A pass curriculum fixes, for every optimizer update i = 0, ..., N-1 of a run, its pass count M: the update runs M
passes of the model and only the last one gets the loss and gradients. P(M=1), the share of single-pass updates,
changes with the progress u = i/(N-1) as one of four variants (first_pass_curve). Every variant keeps the released
recipe's number of single-pass updates and its compute: one forward costs F and one backward 2F, so an update of
depth M costs (M+2)F, and the released recipe (REFERENCES) costs 4N - (number of single-pass updates) F. Variant 4
also draws M = 3 and 4 and so runs fewer updates (mixed_step_count). Seeded sampling with quotas (draw_with_quota)
turns the probabilities into exact counts.

    python -m law_refinement.training.pass_curriculum.schedule <sudoku|maze> <1-4> [--seed 1]

prints the budgets of one schedule as JSON.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
import random


@dataclass(frozen=True)
class Reference:
    """A released training recipe: optimizer updates, share of single-pass updates, training examples."""
    steps: int
    first_share: float
    train_examples: int

    @property
    def first_steps(self):
        return math.floor(self.steps * self.first_share + 0.5)

    @property
    def compute(self):
        return 4 * self.steps - self.first_steps


REFERENCES = {
    'sudoku': Reference(15_385, 0.10, 48_000),
    'maze': Reference(80_000, 0.25, 1_000),
}
BATCH_SIZE = 256


def solve_increasing(measure, target, low, high):
    for _ in range(48):
        middle = (low + high) / 2
        if measure(middle) < target:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def exponential_fall(progress, curvature):
    if curvature == 0:
        return 1 - progress
    return 1 - math.expm1(curvature * progress) / math.expm1(curvature)


def half_linear_mass(steps, peak):
    # Sum the clipped linear ramp on the optimizer-step grid as two arithmetic series.
    positive = steps // 2
    capped = 0
    if peak >= 1:
        capped = math.floor((steps - 1) * (1 - 1 / peak) / 2) + 1
    return capped + peak * (positive - capped) * (1 - (positive + capped - 1) / (steps - 1))


def first_pass_curve(reference, variant, steps):
    if variant == 1:
        peak = 2 * reference.first_steps / steps
        return lambda u: peak * (1 - u)

    if variant == 2:
        midpoint = reference.first_share / 2

        def curve(u, curvature):
            if u <= 0.5:
                return midpoint + (0.5 - midpoint) * exponential_fall(2 * u, curvature)
            return midpoint * exponential_fall(2 * u - 1, curvature)

        def mass(curvature):
            return math.fsum(curve(i / (steps - 1), curvature) for i in range(steps))

        curvature = solve_increasing(mass, reference.first_steps, -24, 24)
        return lambda u: curve(u, curvature)

    peak = reference.first_steps / half_linear_mass(steps, 1)
    if peak > 1:
        peak = solve_increasing(lambda p: half_linear_mass(steps, p), reference.first_steps, 1, 2)
    return lambda u: min(1, peak * max(0, 1 - 2 * u))


def loop_probabilities(u):
    """Conditional probabilities for M = 2, 3, 4 given a multi-pass update."""
    if u <= 0.5:
        p3, p4 = 0.6 * u, 0.2 * u
    else:
        fraction = 2 * (u - 0.5)
        p3 = 0.3 + fraction * (1 / 3 - 0.3)
        p4 = 0.1 + fraction * (1 / 3 - 0.1)
    return 1 - p3 - p4, p3, p4


def mixed_step_count(reference):
    # C(N) = 4N - A + E[number of forwards beyond M = 2].
    def expected_cost(steps):
        p1 = first_pass_curve(reference, 4, steps)
        extra = 0.0
        for i in range(steps):
            u = i / (steps - 1)
            _, p3, p4 = loop_probabilities(u)
            extra += (1 - p1(u)) * (p3 + 2 * p4)
        return 4 * steps - reference.first_steps + extra

    low = (reference.compute + 3 * reference.first_steps + 5) // 6
    high = reference.steps
    while low < high:
        middle = (low + high) // 2
        if expected_cost(middle) < reference.compute:
            low = middle + 1
        else:
            high = middle
    return min((low - 1, low), key=lambda n: abs(expected_cost(n) - reference.compute))


def draw_with_quota(probabilities, quota, rng):
    """Round Bernoulli draws in neighboring pairs while keeping an integer total.

    Normalize the fractional probabilities to the quota and keep endpoints at 0 or 1.
    Each pair transfers probability to one of its outcomes while preserving both
    marginals and their sum. This limits local drift as well as fixing the total.
    """
    chosen = [p == 1 for p in probabilities]
    fractional = [(i, p) for i, p in enumerate(probabilities) if 0 < p < 1]
    remaining = quota - sum(chosen)
    if not 0 <= remaining <= len(fractional):
        raise ValueError(f'Cannot schedule {quota} draws with the given probabilities')
    if not fractional:
        return chosen

    mass = math.fsum(p for _, p in fractional)
    active, carry = None, 0.0
    for index, probability in fractional:
        if remaining <= mass:
            probability *= remaining / mass
        else:
            probability += (1 - probability) * ((remaining - mass) / (len(fractional) - mass))
        if active is None:
            active, carry = index, probability
            continue

        combined = carry + probability
        if combined <= 1:
            if rng.random() * combined >= carry:
                active = index
            carry = combined
        else:
            if rng.random() * (2 - combined) < 1 - probability:
                chosen[active] = True
                active = index
            else:
                chosen[index] = True
            carry = combined - 1

    chosen[active] = carry >= 0.5
    if sum(chosen) != quota:
        raise RuntimeError('Pass sampling did not meet its quota')
    return chosen


def build_schedule(task, variant, seed):
    reference = REFERENCES[task]
    steps = mixed_step_count(reference) if variant == 4 else reference.steps
    progress = [i / (steps - 1) for i in range(steps)]
    p1 = first_pass_curve(reference, variant, steps)
    rng = random.Random(seed)
    first = draw_with_quota([p1(u) for u in progress], reference.first_steps, rng)
    passes = [1 if single else 2 for single in first]

    if variant == 4:
        loop_indices = [i for i, single in enumerate(first) if not single]
        loop_probs = [loop_probabilities(progress[i]) for i in loop_indices]
        extra = reference.compute - (4 * steps - reference.first_steps)
        # N3 + 2*N4 must pay for the extra forwards. Keep N4 near its expected count.
        fours = round(math.fsum(p4 for _, _, p4 in loop_probs))
        fours = max(extra - len(loop_indices), min(extra // 2, fours))
        last_at_four = draw_with_quota([p4 for _, _, p4 in loop_probs], fours, rng)
        eligible_for_three = []
        three_probs = []
        for i, (_, p3, p4), fourth in zip(loop_indices, loop_probs, last_at_four):
            if fourth:
                passes[i] = 4
            else:
                eligible_for_three.append(i)
                three_probs.append(p3 / (1 - p4))
        last_at_three = draw_with_quota(three_probs, extra - 2 * fours, rng)
        for i, third in zip(eligible_for_three, last_at_three):
            if third:
                passes[i] = 3

    counts = Counter(passes)
    compute = sum(m + 2 for m in passes)
    if counts[1] != reference.first_steps or compute != reference.compute:
        raise RuntimeError('Schedule does not match the reference budgets')

    # The lab keeps the final, shorter batch in each epoch. Also report a token-count
    # proxy that weights these updates by their actual number of examples.
    full, remainder = divmod(reference.train_examples, BATCH_SIZE)
    short_fraction = 1 - remainder / BATCH_SIZE if remainder else 0
    weighted_compute = compute - short_fraction * sum(m + 2 for m in passes[full::full + 1])
    weighted_reference = reference.compute - short_fraction * (
        reference.steps // (full + 1)) * (4 - reference.first_share)
    summary = {
        'task': task,
        'variant': variant,
        'seed': seed,
        'updates': steps,
        'counts_by_pass': dict(sorted(counts.items())),
        'forward_equivalents': compute,
        'batch_weighted_forward_equivalents': weighted_compute,
        'batch_weighted_reference_forward_equivalents': weighted_reference,
        'first_pass_probability_at_start_middle_end': [p1(u) for u in (0, 0.5, 1)],
    }
    return passes, summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=REFERENCES)
    parser.add_argument('variant', type=int, choices=range(1, 5))
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    _, summary = build_schedule(args.task, args.variant, args.seed)
    print(json.dumps(summary, indent=2))
