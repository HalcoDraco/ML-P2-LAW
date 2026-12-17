"""Evaluate a checkpoint with the lab's main.py, on the lab's time grid or on the grid used in training.

LAW_TIME_GRID chooses the sampler's times: 'log' or 'linear' replace them with the training grid of the same
length (see rollout.FixedGridPriorRolloutLAW), any other value keeps the lab's grid. The launcher (run.py)
sets it from the recipe and calls main(); run alone, this module takes the lab's Hydra arguments.
"""
import math
import os
import sys

import torch

from law_refinement.paths import LAB, SHIMS

# The lab's modules (main, samplers, ...) are top-level modules of external/law, not a package.
sys.path[:0] = [folder for folder in (str(SHIMS), str(LAB)) if folder not in sys.path]

import main as lab  # noqa: E402
import samplers  # noqa: E402


def disable_unsupported_bf16():
    """On GPUs without bf16, run the lab's bf16 CUDA autocast regions in full precision."""
    if torch.cuda.is_bf16_supported():
        return
    original_autocast = torch.amp.autocast

    def compatible_autocast(device_type, dtype=None, enabled=True, **kwargs):
        if device_type == 'cuda' and dtype == torch.bfloat16:
            enabled = False
        return original_autocast(device_type, dtype=dtype, enabled=enabled, **kwargs)

    torch.amp.autocast = compatible_autocast


def use_training_time_grid():
    """Replace the sampler's times with the log or linear training grid named by LAW_TIME_GRID."""
    if os.environ.get('LAW_TIME_GRID') not in ('log', 'linear'):
        return
    original_init = samplers.LAWSampler.init_state

    def init_log_grid(self, model, num_samples, **kwargs):
        state = original_init(self, model, num_samples, **kwargs)
        count = len(state.timesteps) - 1
        progress = torch.linspace(1, 0, count, device=state.timesteps.device)
        times = (torch.expm1(progress * math.log1p(100)) / 100
                 if os.environ['LAW_TIME_GRID'] == 'log' else progress)
        times[0] = 1
        # The sampler consumes the first N entries and uses N+1 to count steps.
        state.timesteps = torch.cat([times, times.new_zeros(1)])
        return state

    samplers.LAWSampler.init_state = init_log_grid


def main():
    disable_unsupported_bf16()
    use_training_time_grid()
    lab.main()


if __name__ == '__main__':
    main()
