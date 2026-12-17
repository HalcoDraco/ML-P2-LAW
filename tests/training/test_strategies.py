"""Checks of the training strategies and their launcher, on the CPU and without real training runs.

- Each training strategy runs a few updates of a tiny LAW (one block, width 32, sequence 16, batch 4) built from
  a real recipe: its losses stay finite and its weights change.
- The launcher lists and verifies the recipes, and Hydra composes every recipe with its paths moved into this
  repository.

Run from the repository root: python -m unittest discover -s tests/training -t .
"""
import atexit
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import yaml
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from law_refinement.paths import ROOT
from law_refinement.training import run
from law_refinement.training import rollout  # importing it puts the lab's modules on sys.path

import algo  # noqa: E402
import dataloader  # noqa: E402
import samplers  # noqa: E402

OFFICIAL_LAW = algo.LAW

# One recipe per training method and variant: task, prior, loss, lifetimes, carry injection, fine-tuning.
STRATEGY_RECIPES = [
    'training/sudoku/law-sudoku-smoke/35138916-control',                      # law: the lab's training
    'training/sudoku/law-sudoku-multinomial/35153951',                        # on-policy, 100% rollouts
    'training/maze/law-maze-multinomial/35140890',                            # the same on Maze
    'training/maze/law-maze-nelbo-multinomial/35140650',                      # rollouts with the NELBO loss
    'training/sudoku/law-sudoku-persistent/35154444',                         # persistent, fixed lifetime 8
    'training/maze/law-maze-persistent/35297623',                             # the same on Maze
    'training/sudoku/law-sudoku-persistent/36148657',                         # persistent, sampled lifetimes
    'training/sudoku/law-sudoku-persistent/36149943',                         # the same, time scaled to lifetime
    'training/sudoku/table2-from-scratch/36327394-train',                     # on-policy 75/25
    'training/maze/table2-from-scratch/36327398-train',                       # the same on Maze
    'training/sudoku/sudoku-mixed/36140727-sudoku-denoise75-prior25',         # 75/25 with two-pass rollouts
    'training/sudoku/sudoku-mixed-multinomial-carry/'
    '36199347-sudoku-denoise75-prior25-linear32-carry-wrong-correct-total30',  # 75/25 with carry corruption
    'training/maze/maze-mixed-multinomial-carry/'
    '36199343-maze-denoise75-prior25-linear32-carry-wrong10-correct10',       # the same on Maze
    'training/sudoku/table2-from-scratch/36327396-train',                     # persistent 75/25
    'training/sudoku/table2-from-scratch/36327397-train',                     # the same with carry injection
    'training/maze/table2-from-scratch/36327400-train',                       # persistent 75/25 on Maze
    'training/sudoku/sudoku-hybrid-persistent/36280759-intact',               # persistent 75/25, fine-tuning
]


def tiny_config(key):
    """The recipe's configuration with a tiny model and batch, and its model class."""
    raw, record = run.recipe(key)
    config = OmegaConf.create(raw)
    config.model.update(hidden_size=32, cond_dim=32, n_blocks=1, n_heads=4, length=16)
    config.loader.global_batch_size = 4
    algo.LAW = OFFICIAL_LAW
    run.install_model(record['method'], raw)
    model_class = algo.LAW
    algo.LAW = OFFICIAL_LAW
    return config, model_class


def train_tiny(model_class, config, updates=4):
    """Seeded updates with a stand-in trainer. Returns the losses and the weights before and after."""
    torch.manual_seed(1)
    tokenizer = dataloader.get_tokenizer(config)
    # Only the unused perplexity metric needs this auxiliary tokenizer.
    with patch.object(AutoTokenizer, 'from_pretrained', return_value=SimpleNamespace(pad_token='pad')):
        model = model_class(config, tokenizer)
    trainer = SimpleNamespace(accumulate_grad_batches=1, world_size=1, num_nodes=1, node_rank=0,
                              num_devices=1, local_rank=0, global_step=0, barebones=False)
    model._trainer = trainer
    model.log = lambda *args, **kwargs: None
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.optim.lr)
    batch = {'input_ids': torch.randint(1, len(tokenizer), (4, 16)),
             'attention_mask': torch.ones(4, 16, dtype=torch.long)}
    batch['attention_mask'][:, :4] = 0  # a prompt the loss ignores
    before = torch.cat([p.detach().flatten() for p in model.parameters()]).clone()
    losses = []
    for step in range(updates):
        trainer.global_step = step
        optimizer.zero_grad()
        loss = model.training_step(batch, step)
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    after = torch.cat([p.detach().flatten() for p in model.parameters()])
    return torch.stack(losses), before, after


class StrategyTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)
        algo.LAW = OFFICIAL_LAW

    def test_every_method_has_a_recipe_here(self):
        methods = {run.CATALOG[key]['method'] for key in STRATEGY_RECIPES}
        trained = {item['method'] for item in run.CATALOG.values()
                   if item['method'] not in ('evaluate', 'diagnostic')}
        self.assertEqual(methods, trained)

    def test_tiny_training_runs(self):
        for key in STRATEGY_RECIPES:
            with self.subTest(recipe=key):
                config, model_class = tiny_config(key)
                losses, before, after = train_tiny(model_class, config)
                self.assertTrue(torch.isfinite(losses).all(), losses)
                self.assertFalse(torch.equal(before, after), 'the weights did not change')

    def test_mixed_schedule_matches_the_compute_budget(self):
        # Sudoku On-policy 75/25 from scratch: 12,056 updates, a quarter of them rollouts from the prior.
        plan = rollout.training_plan(25, 'sudoku', multinomial_prior=True)
        self.assertEqual(plan['updates'], 12_056)
        self.assertEqual(plan['prior_multinomial'], round(12_056 * 0.25))
        self.assertAlmostEqual(plan['expected_compute_in_forwards'], plan['compute_target_in_forwards'], delta=5)


class EvaluationGridTest(unittest.TestCase):

    def test_log_grid_is_the_training_grid(self):
        """With LAW_TIME_GRID=log, the sampler's 16 times are the log grid of the 16-pass rollouts."""
        from law_refinement.training import evaluate
        lab_init = samplers.LAWSampler.init_state
        stub = SimpleNamespace(config=SimpleNamespace(algo={'rollout_grid_size': 16, 'rollout_grid_type': 'log'}))
        try:
            samplers.LAWSampler.init_state = lambda self, model, num_samples, **kwargs: SimpleNamespace(
                timesteps=torch.linspace(1, 0, 17))
            with patch.dict(os.environ, LAW_TIME_GRID='log'):
                evaluate.use_training_time_grid()
                state = samplers.LAWSampler.init_state(None, None, 1)
        finally:
            samplers.LAWSampler.init_state = lab_init
        expected = rollout.FixedGridPriorRolloutLAW._rollout_times(stub, 16, 'cpu')
        self.assertTrue(torch.equal(state.timesteps[:16], expected))
        self.assertEqual(state.timesteps[16].item(), 0)


class LauncherTest(unittest.TestCase):

    def launcher(self, *arguments):
        with patch.object(sys, 'argv', ['run', *arguments]), redirect_stdout(StringIO()) as output:
            run.main()
        return output.getvalue()

    def test_list(self):
        lines = self.launcher('list', '36327397').splitlines()
        self.assertIn('training/sudoku/table2-from-scratch/36327397-train hybrid-scratch 36327397 l40s', lines)

    def test_verify(self):
        self.assertEqual(self.launcher('verify').strip(), f'{len(run.CATALOG)} recipes verified')

    def test_paths_move_into_the_repository(self):
        cfg, record = run.recipe('evaluation/sudoku/table2-from-scratch/36327396-official-180')
        with tempfile.TemporaryDirectory() as output, patch.dict(os.environ, clear=False) as environment:
            environment.pop('LAW_REPLAY_GROUP', None)
            run.runtime_config(cfg, record, Path(output), None)
            self.assertEqual(cfg['sudoku']['output_dir'], output)
        self.assertEqual(cfg['data']['cache_dir'], str(ROOT / 'data_cache'))
        self.assertEqual(Path(cfg['eval']['checkpoint_path']).relative_to(ROOT / 'outputs' / 'training'),
                         Path('runs/table2-from-scratch-20261211.Qzk8Kv/36327396-train/checkpoints/86-16327.ckpt'))

    def test_one_parameter_changes_a_recipe(self):
        cfg, _ = run.recipe('training/sudoku/table2-from-scratch/36327396-train')
        run.apply_overrides(cfg, ['algo.persistent_steps=16', 'training.finetune_path=/tmp/x.ckpt'])
        self.assertEqual((cfg['algo']['persistent_steps'], cfg['training']['finetune_path']), (16, '/tmp/x.ckpt'))
        with self.assertRaises(KeyError):
            run.apply_overrides(cfg, ['algo.no_such_setting=1'])

    def test_compose_every_recipe(self):
        """Hydra composes each recipe as the lab's main.py would receive it, with no path left on the cluster."""
        saved = (samplers.LAWSampler.init_state, samplers.LAWSampler.step, torch.amp.autocast)
        directory, arguments = os.getcwd(), list(sys.argv)
        try:
            with patch.object(atexit, 'register'), patch.dict(os.environ, clear=False):
                for key in run.CATALOG:
                    cluster = run.historical_root(run.recipe(key)[0])
                    with self.subTest(recipe=key), redirect_stdout(StringIO()) as printed:
                        run.execute(key, None, compose_only=True)
                        composed = yaml.safe_load(printed.getvalue())
                        self.assertEqual(composed['data']['cache_dir'], str(ROOT / 'data_cache'))
                        self.assertNotIn(cluster, printed.getvalue())
                    samplers.LAWSampler.init_state, samplers.LAWSampler.step, torch.amp.autocast = saved
        finally:
            samplers.LAWSampler.init_state, samplers.LAWSampler.step, torch.amp.autocast = saved
            os.chdir(directory)
            sys.argv[:] = arguments


if __name__ == '__main__':
    unittest.main()
