"""On-policy training: losses of rollouts from the uniform prior, and the schedule that mixes them with
standard denoising updates."""
import math
from random import Random
from dataclasses import replace
import sys

import torch

from law_refinement.paths import LAB, SHIMS

# The lab's modules (algo, samplers, ...) are top-level modules of external/law, not a package.
sys.path[:0] = [folder for folder in (str(SHIMS), str(LAB)) if folder not in sys.path]

import algo  # noqa: E402


class PriorRolloutLAW(algo.LAW):
    allowed_losses = ('ce',)

    def __init__(self, config, tokenizer):
        if config.algo.loss not in self.allowed_losses or config.algo.pass_objective != 'last_only':
            raise ValueError(f'Prior rollout requires a last-pass loss in {self.allowed_losses}')
        super().__init__(config, tokenizer)

    def _rollout_times(self, pass_count, device):
        return torch.linspace(
            1, self.config.training.sampling_eps,
            self.config.sampler.steps + 1, device=device,
        )[:pass_count]

    def _pass_schedule(self, t, pass_count):
        schedule = self._rollout_times(pass_count, t.device)
        times = schedule[:, None].expand(-1, t.shape[0])
        dalpha, alpha = self.noise(times)
        sigma = self._sigma_from_alphat(alpha.unsqueeze(-1))
        sigma = self._process_sigma(sigma.flatten(0, 1)).reshape(pass_count, -1)
        # Pass the loss-time noise level, independently of prior initialization.
        return sigma, alpha[-1, :, None], dalpha[-1, :, None], times[0]

    def q_xt(self, x, alpha_t, use_pure_noise, valid_tokens=None):
        return super().q_xt(x, alpha_t, use_pure_noise=True, valid_tokens=valid_tokens)


class FixedGridPriorRolloutLAW(PriorRolloutLAW):
    def _rollout_times(self, pass_count, device):
        # Space log(1 + 100*t) evenly so that zero is a valid endpoint.
        count = self.config.algo.get('rollout_grid_size', 16)
        progress = torch.linspace(1, 0, count, device=device)
        kind = self.config.algo.get('rollout_grid_type', 'log')
        if kind not in ('log', 'linear'):
            raise ValueError(f'Unknown rollout grid: {kind}')
        times = (torch.expm1(progress * math.log1p(100)) / 100
                 if kind == 'log' else progress)
        times[0] = 1
        return times[:pass_count]


class FixedGridDiffusionLossLAW(FixedGridPriorRolloutLAW):
    allowed_losses = ('elbo',)

    def _pass_loss(self, log_p, xt, x0, alpha, dalpha, valid_tokens):
        # Couple q(z_t | x_0) to the rollout through its uniform prior tokens.
        # z_t is auxiliary to the loss and never goes into the final forward.
        keep_clean = torch.rand(x0.shape, device=x0.device) < alpha
        auxiliary_xt = torch.where(keep_clean, x0, xt)
        endpoint = alpha >= 1
        safe_alpha = torch.where(endpoint, 0.5, alpha)
        diffusion = self.nll_per_token(log_p, auxiliary_xt, x0, safe_alpha, dalpha)
        reconstruction = -log_p.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
        loss = torch.where(endpoint, reconstruction, diffusion)
        return loss if valid_tokens is None else loss * valid_tokens


def probabilities(size, kind, p1=0.1, p2=0.5):
    if kind == 'uniform':
        return [1 / size] * size
    tail = ([math.log((m + 1) / m) for m in range(3, size + 1)]
            if kind == 'log' else list(range(size - 2, 0, -1)))
    return [p1, p2] + [(1 - p1 - p2) * w / sum(tail) for w in tail]


# Each pair is (intercept, slope) in the time of the receiving pass.
CARRY_CORRUPTION = {
    'wrong-max20': ((0.05, 0.15), (0.0, 0.0)),
    'wrong-max10': ((0.05, 0.05), (0.0, 0.0)),
    'wrong10-correct10': ((0.05, 0.05), (0.10, -0.05)),
    'wrong-correct-total20': ((1 / 15, 1 / 15), (2 / 15, -1 / 15)),
    'wrong-correct-total30': ((0.10, 0.10), (0.20, -0.10)),
}


def training_plan(prior_percent, task='sudoku', multinomial_prior=False):
    if prior_percent not in (25, 75):
        raise ValueError('The uniform-prior percentage must be 25 or 75.')
    reference_updates, denoising_one_pass_prob, warmup_fraction = {
        'sudoku': (15_385, 0.10, 0.1625),
        'maze': (80_000, 0.25, 2500 / 80_000),
    }[task]
    # Use the same budget as the released control, rounded to a whole forward.
    budget = round(reference_updates * (4 - denoising_one_pass_prob))
    if multinomial_prior:
        prior_distribution = probabilities(32, 'log')
        expected_prior_passes = sum(m * p for m, p in enumerate(prior_distribution, 1))
        cost_per_update = 4 + (expected_prior_passes - 2) * prior_percent / 100
        steps = round(budget / cost_per_update)
        prior_steps = round(steps * prior_percent / 100)
        return {
            'updates': steps,
            'warmup_updates': round(steps * warmup_fraction),
            'prior_multinomial': prior_steps,
            'denoising_one_pass': 0,
            'denoising_two_pass': steps - prior_steps,
            'compute_target_in_forwards': budget,
            'expected_compute_in_forwards': 4 * (steps - prior_steps) + (2 + expected_prior_passes) * prior_steps,
            'prior_pass_probabilities': prior_distribution,
        }
    cost_per_update = 4 - denoising_one_pass_prob * (1 - prior_percent / 100)
    steps = round(budget / cost_per_update)
    prior_steps = round(steps * prior_percent / 100)
    denoising_one_pass = 4 * steps - budget
    return {
        'updates': steps,
        'warmup_updates': round(steps * warmup_fraction),
        'prior_two_pass': prior_steps,
        'denoising_one_pass': denoising_one_pass,
        'denoising_two_pass': steps - prior_steps - denoising_one_pass,
        'compute_in_forwards': budget,
    }


def mixed_model(prior_percent, task, multinomial_prior):
    maze = task == 'maze'
    plan = training_plan(prior_percent, task, multinomial_prior)
    prior_updates = plan['prior_multinomial' if multinomial_prior else 'prior_two_pass']
    official_law = algo.LAW

    class MixedLAW(PriorRolloutLAW):
        allowed_losses = ('elbo',) if maze else ('ce',)

        def __init__(self, config, tokenizer):
            super().__init__(config, tokenizer)
            updates = torch.tensor(
                [0] * plan['denoising_one_pass']
                + [1] * plan['denoising_two_pass']
                + [2] * prior_updates,
                dtype=torch.int8,
            )
            generator = torch.Generator().manual_seed(config.seed + 1)
            self._mixed_updates = updates[torch.randperm(len(updates), generator=generator)].tolist()
            self._mixed_update = None
            variant = config.algo.get('carry_token_corruption')
            self._carry_corruption = CARRY_CORRUPTION[variant] if variant else None
            if maze and variant:
                self._maze_open_id = tokenizer.open_id
                self._maze_path_id = tokenizer.path_id
            self._clean_targets = None
            self._receiving_time = None
            self._corruption_after_pass = 0

        def nll(self, input_tokens, output_tokens, context,
                current_accumulation_step=None, train_mode=False, valid_tokens=None):
            self._mixed_update = self._mixed_updates[self.global_step] if train_mode else None
            if self._carry_corruption is not None and self._mixed_update in (1, 2):
                self._clean_targets = input_tokens
            try:
                return super().nll(input_tokens, output_tokens, context,
                                   current_accumulation_step, train_mode, valid_tokens)
            finally:
                self._mixed_update = None
                self._clean_targets = None
                self._receiving_time = None
                self._corruption_after_pass = 0

        def _sample_pass_count(self):
            if multinomial_prior and self._mixed_update == 2:
                return super()._sample_pass_count()
            return 1 if self._mixed_update == 0 else 2

        def _rollout_times(self, pass_count, device):
            if multinomial_prior:
                return FixedGridPriorRolloutLAW._rollout_times(self, pass_count, device)
            return super()._rollout_times(pass_count, device)

        def _pass_schedule(self, t, pass_count):
            if self._mixed_update == 2:
                schedule = super()._pass_schedule(t, pass_count)
                if self._clean_targets is not None and pass_count > 1:
                    if multinomial_prior:
                        rng = Random(self.config.seed + 20_000 + self.global_step)
                        self._corruption_after_pass = rng.randrange(pass_count - 1)
                    self._receiving_time = self._rollout_times(pass_count, t.device)[
                        self._corruption_after_pass + 1]
            else:
                schedule = official_law._pass_schedule(self, t, pass_count)
                if self._clean_targets is not None:
                    dt = self.config.algo.dt if self.config.algo.advance_time_between_passes else 0
                    self._receiving_time = schedule[-1] - dt
            return schedule

        def q_xt(self, x, alpha_t, use_pure_noise, valid_tokens=None):
            return official_law.q_xt(self, x, alpha_t, self._mixed_update == 2, valid_tokens)

        def _pass_loss(self, log_p, xt, x0, alpha, dalpha, valid_tokens):
            if maze and self._mixed_update == 2:
                # The pure-prior rollout has no corrupted clean sample for the NELBO.
                loss = -log_p.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
                return loss if valid_tokens is None else loss * valid_tokens
            return super()._pass_loss(log_p, xt, x0, alpha, dalpha, valid_tokens)

        def _start_trajectory(self, xt, valid_tokens, train_mode):
            trajectory, forward = super()._start_trajectory(xt, valid_tokens, train_mode)
            if self._receiving_time is None:
                return trajectory, forward

            pass_index = 0

            def forward_with_corruption(state, sigma, *, return_carry, **kwargs):
                nonlocal pass_index
                log_p, next_state = forward(state, sigma, return_carry=return_carry, **kwargs)
                if return_carry and pass_index == self._corruption_after_pass:
                    next_state = replace(next_state, carry=self._corrupt_carry(next_state.carry, valid_tokens))
                pass_index += 1
                return log_p, next_state

            return trajectory, forward_with_corruption

        def _corrupt_carry(self, carry, valid_tokens):
            targets = self._clean_targets
            t = self._receiving_time.clamp(0, 1).reshape(-1, 1)
            (wrong_base, wrong_slope), (correct_base, correct_slope) = self._carry_corruption
            p_wrong = wrong_base + wrong_slope * t
            p_correct = correct_base + correct_slope * t
            if maze:
                # Only the path marking of traversable answer cells can change.
                eligible = (targets == self._maze_open_id) | (targets == self._maze_path_id)
            else:
                # The Sudoku answer contains digits and row separators.
                eligible = (targets >= 1) & (targets <= 9)
            eligible &= valid_tokens.bool()
            rng = torch.Generator(device=targets.device)
            rng.manual_seed(self.config.seed + 10_000 + self.global_step)
            draw = torch.rand(targets.shape, device=targets.device, generator=rng)
            wrong = eligible & (draw < p_wrong)
            inject = eligible & (draw < p_wrong + p_correct)
            if maze:
                wrong_tokens = self._maze_open_id + self._maze_path_id - targets
            else:
                offset = torch.randint(1, 9, targets.shape, device=targets.device, generator=rng)
                wrong_tokens = (targets - 1 + offset) % 9 + 1
            tokens = torch.where(wrong, wrong_tokens, targets)
            embeddings = self.backbone.vocab_embed(tokens).to(carry.dtype)
            return torch.where(inject.unsqueeze(-1), embeddings, carry)

    return MixedLAW
