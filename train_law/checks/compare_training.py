"""Compare seeded CPU updates with the archived sciCORE implementations."""
import argparse
from contextlib import redirect_stdout
import importlib.util
from io import StringIO
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / 'code'), str(HERE.parent / 'github/law'),
                str(HERE.parent / 'shims')]
import run
import algo
import dataloader
import main as lab

BASE = algo.LAW
BUNDLE = 'runs/table2-from-scratch-20261211.Qzk8Kv'
ARCHIVED = {
    'rollout': ('scripts/scicore/train_law_rollout.py', 'FixedGridPriorRolloutLAW'),
    'rollout-nelbo': ('scripts/scicore/train_law_rollout.py', 'FixedGridDiffusionLossLAW'),
    'fixed-lifetime': ('scripts/scicore/train_persistent_sudoku.py', 'PersistentSudokuLAW'),
    'sampled-lifetime': ('runs/persistent-stop8-20261209-rUbN0b/train_persistent_sudoku.py',
                         'PersistentSudokuLAW'),
    'scaled-lifetime': ('runs/persistent-linear32-by-lifetime-pNZvVH/train_persistent_sudoku.py',
                        'PersistentSudokuLAW'),
    'hybrid-scratch': (BUNDLE + '/train_persistent.py', 'HybridLAW'),
    'hybrid-finetune': ('runs/sudoku-hybrid-persistent-20261211.ooYQOm/train.py', 'HybridSudokuLAW'),
}


def load_source(path):
    spec = importlib.util.spec_from_file_location('reference_' + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reference_class(archive, record, config):
    algo.LAW = BASE
    method = record['method']
    if method == 'law':
        return BASE
    if method == 'mixed':
        recipe = config.algo.get('carry_token_corruption', '') or ''
        family = record['source'].split('/')[1]
        source = 'scripts/scicore/train_sudoku_mixed.py'
        if family.startswith('table2-') or recipe.startswith('wrong-correct-total'):
            source = BUNDLE + '/train_sudoku_mixed.py'
        elif family == 'maze-mixed-multinomial-carry':
            source = 'runs/maze-mixed-multinomial-carry/launch-clcp8p/train_sudoku_mixed.py'
        module = load_source(archive / source)
        # Stop after the old launcher has installed its model class.
        with patch.object(lab, 'main'), patch.object(sys, 'argv', ['train']), redirect_stdout(StringIO()):
            module.main(config.algo.mixed_prior_percent, config.data.train,
                        config.algo.get('mixed_multinomial_prior', False))
        return algo.LAW
    source, name = ARCHIVED[method]
    return getattr(load_source(archive / source), name)


def trial(model_class, config, tokenizer):
    torch.manual_seed(1)
    # Only the unused perplexity metric needs this auxiliary tokenizer.
    with patch.object(AutoTokenizer, 'from_pretrained', return_value=SimpleNamespace(pad_token='pad')):
        model = model_class(config, tokenizer)
    trainer = SimpleNamespace(accumulate_grad_batches=1, world_size=1, num_nodes=1,
                              node_rank=0, num_devices=1, local_rank=0, global_step=0, barebones=False)
    model._trainer = trainer
    model.log = lambda *args, **kwargs: None
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.optim.lr)
    batch = {'input_ids': torch.randint(1, len(tokenizer), (4, 16)),
             'attention_mask': torch.ones(4, 16, dtype=torch.long)}
    batch['attention_mask'][:, :4] = 0
    losses = []
    for step in range(7):
        trainer.global_step = step
        optimizer.zero_grad()
        loss = model.training_step(batch, step)
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    tensors = dict(getattr(model, 'pool', None) or {})
    tensors['loss'] = torch.stack(losses)
    tensors['parameters'] = torch.cat([p.detach().flatten() for p in model.parameters()])
    tensors['rng'] = torch.get_rng_state()
    return tensors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='Root of the original sciCORE project')
    archive = parser.parse_args().archive.resolve()
    sys.path.append(str(archive / BUNDLE))
    torch.set_num_threads(1)
    verified = 0
    for key in run.CATALOG:
        if not key.startswith('training/'):
            continue
        raw, record = run.recipe(key)
        config = OmegaConf.create(raw)
        config.model.update(hidden_size=32, cond_dim=32, n_blocks=1, n_heads=4, length=16)
        config.loader.global_batch_size = 4
        tokenizer = dataloader.get_tokenizer(config)
        original = reference_class(archive, record, config)
        algo.LAW = BASE
        run.install_model(record['method'], raw)
        reference = trial(original, config, tokenizer)
        replay = trial(algo.LAW, config, tokenizer)
        assert reference.keys() == replay.keys() and torch.isfinite(reference['loss']).all(), key
        for name in reference:
            if not torch.equal(reference[name], replay[name]):
                raise AssertionError(f'{key}: {name} differs')
        verified += 1
    print(f'{verified} training recipes passed the seven-update comparison')


if __name__ == '__main__':
    main()
