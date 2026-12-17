"""Matched Sudoku continuations for calibrating the LAW clock."""

import argparse
import copy
import gc
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / '.cache' / 'clock_calibration_20261214'
os.environ.setdefault('MPLCONFIGDIR', str(WORK / 'matplotlib'))
sys.path.insert(0, str(ROOT / 'scripts'))
from record_trajectories import registry  # sets the lab and shim import paths

import numpy as np
import torch
import main as lab_main  # registers the config resolvers
from algo import LAW
from dataloader import SudokuTokenizer, get_sudoku_dataset
from models.dit_loop import LAWTrajectory
from probes import Capture, sampler_sigma

DEVICE = torch.device('cuda')
STEPS = 64
CALIBRATION_ROWS = 128
TEST_ROWS = 512
EVAL_BATCH = 32
SAMPLING_SEED = 1
FIT_SEED = 90210


def load_study():
    checkpoint = registry.get('sudoku-hard').checkpoint
    saved = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=False)
    config = saved['hyper_parameters']['config']
    del saved
    config.data.cache_dir = str(ROOT / 'data_cache')
    config.sudoku.output_dir = str(WORK)
    config.eval.checkpoint_path = str(checkpoint)
    assert list(config.algo.pass_count_probabilities) == [0.1, 0.9]
    assert config.algo.loss == 'ce' and config.algo.stop_gradient_between_passes
    assert config.algo.advance_time_between_passes and config.algo.pass_objective == 'last_only'
    assert not config.model.mode_embedding and not config.model.embed_norm
    assert not config.algo.carry_regularization.gaussian_std
    assert not config.algo.carry_regularization.rotation_fraction
    if config.allow_tf32:
        torch.set_float32_matmul_precision('high')

    tokenizer = SudokuTokenizer()
    dataset = get_sudoku_dataset(config, tokenizer).with_format('numpy', columns=['input_ids'])
    model = LAW.load_from_checkpoint(
        str(checkpoint), tokenizer=tokenizer, config=config, strict=True, map_location='cpu',
    )
    gc.collect()
    model.to(DEVICE)
    model._eval_mode()
    model.ema = None
    model.requires_grad_(False)
    return model, tokenizer, dataset


def tensors(rows, tokenizer):
    clean = torch.as_tensor(rows, dtype=torch.long, device=DEVICE)
    prefix = tokenizer.prompt_len
    valid = (torch.arange(clean.shape[1], device=DEVICE) >= prefix).expand_as(clean)
    blank = clean[:, 1:prefix - 1] == tokenizer.empty_token_id
    assert clean.shape[1] - prefix == blank.shape[1]
    return clean, valid, blank


def predict(backbone, trajectory, sigma, *, update=False, temperature=1.0):
    with Capture(backbone) as capture:
        log_p, next_trajectory = backbone.forward_law(
            trajectory, sigma, prediction_grad=False, return_carry=update,
            carry_temperature=temperature,
        )
    return capture.logits[0], log_p, next_trajectory


def scalar_sigma(model, clock, n):
    return sampler_sigma(model, clock, n)[0]


def corrupt(clean, valid, noise, tokens, alpha):
    return torch.where(valid & (noise < 1 - alpha), tokens, clean)


def training_loss(backbone, trajectory, sigma, clean, prefix):
    log_p, _ = backbone.forward_law(trajectory, sigma, prediction_grad=True, return_carry=False)
    return -log_p[:, prefix:].gather(-1, clean[:, prefix:, None]).float().mean()


def fit(args):
    tick = time.monotonic()
    model, tokenizer, dataset = load_study()
    if args.updates * args.batch > len(dataset['train']):
        raise ValueError('The fit uses a distinct training puzzle for each example')
    order = np.random.default_rng(args.fit_seed).permutation(len(dataset['train']))
    rows = dataset['train'][order[:args.updates * args.batch].tolist()]['input_ids']
    torch.manual_seed(args.fit_seed)
    # Hold the released proposer and the token embeddings fixed in both continuations.
    mix, only = [copy.deepcopy(model.backbone).train().requires_grad_(True) for _ in range(2)]
    for arm in (mix, only):
        arm.vocab_embed.matrix.requires_grad_(False)
    optimizers = [torch.optim.AdamW(arm.parameters(), lr=args.lr, weight_decay=0, fused=True)
                  for arm in (mix, only)]
    prefix = tokenizer.prompt_len
    weights = (0.1, 0.9)
    losses = []
    for step in range(args.updates):
        clean, valid, _ = tensors(rows[step * args.batch:(step + 1) * args.batch], tokenizer)
        time_draw = model._sample_t(args.batch, None)
        raw_sigmas, raw_alpha, _, _ = model._pass_schedule(time_draw, 1)
        carry_sigmas, carry_alpha, _, _ = model._pass_schedule(time_draw, 2)
        noise = torch.rand(clean.shape, device=DEVICE)
        tokens = model.prior_sample(*clean.shape)
        raw_tokens = corrupt(clean, valid, noise, tokens, raw_alpha)
        proposal_tokens = corrupt(clean, valid, noise, tokens, carry_alpha)
        raw = LAWTrajectory(raw_tokens, valid, True, None)
        proposal = LAWTrajectory(proposal_tokens, valid, True, None)
        temperature = model._carry_temperatures(args.batch, 2, DEVICE, True)[0]
        _, _, carried = predict(model.backbone, proposal, carry_sigmas[0],
                                update=True, temperature=temperature)

        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        rng = torch.cuda.get_rng_state()
        loss_mix = training_loss(mix, carried, carry_sigmas[1], clean, prefix)
        (weights[1] * loss_mix).backward()
        torch.cuda.set_rng_state(rng)  # identical dropout on the paired carried examples
        loss_only = training_loss(only, carried, carry_sigmas[1], clean, prefix)
        loss_only.backward()
        loss_raw = training_loss(mix, raw, raw_sigmas[0], clean, prefix)
        (weights[0] * loss_raw).backward()
        for arm, optimizer in zip((mix, only), optimizers):
            torch.nn.utils.clip_grad_norm_(arm.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        losses.append([float(loss.detach()) for loss in (loss_raw, loss_mix, loss_only)])
        if step == 0 or (step + 1) % 32 == 0 or step + 1 == args.updates:
            print(f'fit {step + 1}/{args.updates}  {time.monotonic() - tick:.1f} s  '
                  f'mean CE (raw, mix carry, only carry) {np.mean(losses[-32:], axis=0)}', flush=True)

    path = WORK / args.name
    path.mkdir(parents=True, exist_ok=False)
    for name, arm in (('mix', mix), ('carry', only)):
        torch.save({key: value.detach().cpu() for key, value in arm.state_dict().items()}, path / f'{name}.pt')
    (path / 'fit.json').write_text(json.dumps({
        'updates': args.updates, 'batch': args.batch, 'lr': args.lr, 'seed': args.fit_seed,
        'gpu': torch.cuda.get_device_name(), 'seconds': time.monotonic() - tick, 'losses': losses,
    }, indent=2) + '\n')
    print(f'Wrote paired continuations to {path}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='fit')
    parser.add_argument('--updates', type=int, default=256)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--fit-seed', type=int, default=FIT_SEED)
    fit(parser.parse_args())
