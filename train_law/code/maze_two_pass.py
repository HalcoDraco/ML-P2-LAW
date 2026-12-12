import atexit
import json
import os
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

root = Path.cwd()
sys.path.insert(0, str(root / 'github/law'))
import samplers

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

samplers.LAWSampler.init_state = two_pass_init
samplers.LAWSampler.step = paired_step
atexit.register(save)
runpy.run_path(str(Path(__file__).with_name('evaluate.py')), run_name='__main__')
