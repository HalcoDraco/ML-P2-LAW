"""Diagnostic of the first two passes on Maze: evaluate with the sampler cut to two passes, and save the argmax
answer of the first pass of every maze as a JSON list to the file named by MAZE_FIRST_PREDICTIONS."""
import atexit
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from law_refinement.paths import LAB, SHIMS

# The lab's modules (samplers, ...) are top-level modules of external/law, not a package.
sys.path[:0] = [folder for folder in (str(SHIMS), str(LAB)) if folder not in sys.path]

import samplers  # noqa: E402

from law_refinement.training import evaluate  # noqa: E402

first_predictions = []
original_init = samplers.LAWSampler.init_state
original_step = samplers.LAWSampler.step


def two_pass_init(self, *args, **kwargs):
    state = original_init(self, *args, **kwargs)
    state.timesteps = state.timesteps[:3]
    return state


def paired_step(self, model, state):
    if state.step_idx != 0:
        return original_step(self, model, state)
    forward = model.backbone.forward_law

    def record_first(*args, **kwargs):
        log_p, carry = forward(*args, **kwargs)
        tokens = log_p[:, state.start_idx:].argmax(-1).cpu()
        first_predictions.extend(model.tokenizer.decode(row) for row in tokens)
        return log_p, carry

    with patch.object(model.backbone, 'forward_law', record_first):
        return original_step(self, model, state)


def save():
    path = Path(os.environ['MAZE_FIRST_PREDICTIONS'])
    path.write_text(json.dumps(first_predictions) + '\n')


def main():
    samplers.LAWSampler.init_state = two_pass_init
    samplers.LAWSampler.step = paired_step
    atexit.register(save)
    evaluate.main()


if __name__ == '__main__':
    main()
