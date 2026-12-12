"""Run official Sudoku evaluation with linear or training-matched log times."""
import math
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'github/law'))
import main as lab
import samplers

if not torch.cuda.is_bf16_supported():
    original_autocast = torch.amp.autocast

    def compatible_autocast(device_type, dtype=None, enabled=True, **kwargs):
        if device_type == 'cuda' and dtype == torch.bfloat16:
            enabled = False
        return original_autocast(device_type, dtype=dtype, enabled=enabled, **kwargs)

    torch.amp.autocast = compatible_autocast

if os.environ.get('LAW_TIME_GRID') in ('log', 'linear'):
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

lab.main()
