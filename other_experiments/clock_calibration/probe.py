"""Measure solution progress at fixed inputs and choose a lower LAW clock."""

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from study import (CALIBRATION_ROWS, DEVICE, EVAL_BATCH, SAMPLING_SEED, STEPS, TEST_ROWS, WORK,
                   corrupt, load_study, predict, scalar_sigma, tensors)
from models.dit_loop import LAWTrajectory
from probes import embedding_scale, sampler_sigma
from samplers import sample_categorical

OFFSETS = np.array([0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 63])
PROBE_PASSES = np.array([2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 40, 48, 56, 64])
STATS = ('mass', 'ce', 'wrong_mass_sum', 'n_wrong', 'tv', 'correct', 'embedding_move', 'embedding_gain')
ARMS = ('release', 'mix', 'carry')
DOMAINS = ('rollout', 'training_carry')


def paired_models(model, name):
    arms = []
    for arm in ARMS[1:]:
        backbone = copy.deepcopy(model.backbone)
        backbone.load_state_dict(torch.load(WORK / name / f'{arm}.pt', map_location='cpu', weights_only=True))
        assert torch.equal(backbone.vocab_embed.matrix, model.backbone.vocab_embed.matrix)
        arms.append(backbone.eval())
    return arms


def probabilities(logits, prefix):
    return logits[:, prefix:].float().log_softmax(-1)


def top_token(values):
    return values.topk(values.shape[-1], dim=-1).indices[..., 0]


def true_mass(logp, answer, blank):
    p_y = logp.gather(-1, answer[..., None])[..., 0].exp()
    return (p_y * blank).sum(-1) / blank.sum(-1)


def embedding_distance(delta, gram):
    delta = delta.double()
    return ((delta @ gram * delta).sum(-1).clamp_min(0)).sqrt()


def metrics(logp, q, answer, blank, gram):
    previous_wrong = blank & (top_token(q) != answer)
    logp_y = logp.gather(-1, answer[..., None])[..., 0]
    n_blank = blank.sum(-1)
    p = logp.exp()
    tv = (p - q).abs().sum(-1) / 2
    truth = torch.nn.functional.one_hot(answer, num_classes=p.shape[-1])
    embedding_move = embedding_distance(p - q, gram)
    embedding_gain = embedding_distance(q - truth, gram) - embedding_distance(p - truth, gram)
    values = (
        (logp_y.exp() * blank).sum(-1) / n_blank,
        -(logp_y * blank).sum(-1) / n_blank,
        (logp_y.exp() * previous_wrong).sum(-1),
        previous_wrong.sum(-1),
        (tv * blank).sum(-1) / n_blank,
        (top_token(logp) == answer).all(-1),
        (embedding_move * blank).sum(-1) / n_blank,
        (embedding_gain * blank).sum(-1) / n_blank,
    )
    return torch.stack(values, dim=-1)


def start_run(model, clean, prefix):
    return model.sampler.init_state(
        model, len(clean), num_steps=STEPS, prefix_tokens=clean[:, :prefix],
        prefix_lengths=torch.full((len(clean),), prefix, device=DEVICE),
    )


def solve_schedule(outcomes, target, allowed):
    """Minimize squared probability errors on the probed grid, with t'<=t and monotone t'."""
    error = np.full_like(outcomes, np.inf, dtype=np.float64)
    parent = np.full(outcomes.shape, -1, dtype=np.int64)
    error[0, 0] = 0
    for i in range(1, STEPS):
        for j in allowed[i]:
            k = int(np.argmin(error[i - 1, :j + 1]))
            cost = (outcomes[i, j] - target[i])**2
            # Prefer the smaller clock change when two fits are numerically indistinguishable.
            error[i, j] = error[i - 1, k] + cost + 1e-14 * (j - i)**2
            parent[i, j] = k
    chosen = np.empty(STEPS, dtype=int)
    chosen[-1] = int(np.argmin(error[-1]))
    for i in range(STEPS - 1, 0, -1):
        chosen[i - 1] = parent[i, chosen[i]]
    assert chosen[0] == 0 and np.all(chosen >= np.arange(STEPS)) and np.all(np.diff(chosen) >= 0)
    return chosen


@torch.no_grad()
def calibrate(model, tokenizer, rows, mix, only, schedule_path):
    prefix = tokenizer.prompt_len
    allowed = [np.array([0])] + [np.unique(np.minimum(i + OFFSETS, STEPS - 1))
                                 for i in range(1, STEPS)]
    surface = np.full((len(rows), STEPS, STEPS), np.nan, dtype=np.float32)
    reference = np.full((len(rows), STEPS, 3), np.nan, dtype=np.float32)
    torch.manual_seed(SAMPLING_SEED)
    for start in range(0, len(rows), EVAL_BATCH):
        batch = slice(start, start + EVAL_BATCH)
        clean, _, blank = tensors(rows[batch], tokenizer)
        answer = clean[:, prefix:]
        state = start_run(model, clean, prefix)
        clocks = state.timesteps[:STEPS].cpu().numpy()
        sigmas = [scalar_sigma(model, clock, len(clean)) for clock in state.timesteps[:STEPS]]
        trajectory = state.trajectory
        surface_gpu = torch.full((len(clean), STEPS, STEPS), torch.nan, device=DEVICE)
        reference_gpu = torch.full((len(clean), STEPS, 3), torch.nan, device=DEVICE)
        for i, sigma in enumerate(sigmas):
            logits, logp, next_trajectory = predict(model.backbone, trajectory, sigma, update=True)
            base_pred = probabilities(logits, prefix)
            surface_gpu[:, i, i] = true_mass(base_pred, answer, blank)
            if i:
                for column, backbone in enumerate((mix, only), start=1):
                    logits, _, _ = predict(backbone, trajectory, sigma)
                    reference_gpu[:, i, column] = true_mass(probabilities(logits, prefix), answer, blank)
                for j in allowed[i][1:]:
                    logits, _, _ = predict(model.backbone, trajectory, sigmas[j])
                    surface_gpu[:, i, j] = true_mass(probabilities(logits, prefix), answer, blank)
            reference_gpu[:, i, 0] = true_mass(q_logp, answer, blank) if i else 0
            q_logp = base_pred
            trajectory = next_trajectory
        sample_categorical(logp[:, prefix:].exp())  # keep the lab's RNG stream across batches
        surface[batch] = surface_gpu.cpu().numpy()
        reference[batch] = reference_gpu.cpu().numpy()
        print(f'calibration {min(start + EVAL_BATCH, len(rows))}/{len(rows)}', flush=True)

    outcomes = surface.mean(axis=0, dtype=np.float64)
    input_mass, mixed, carry = reference.mean(axis=0, dtype=np.float64).T
    base = outcomes.diagonal()
    excess = mixed - carry
    excess[0] = 0.0
    target = base - np.maximum(excess, 0)
    chosen = solve_schedule(outcomes, target, allowed)
    time_values = clocks[chosen].astype(float).tolist()
    schedule_path.write_text(json.dumps(time_values, indent=2) + '\n')
    np.savez_compressed(WORK / 'calibration.npz', t=clocks, chosen=chosen, surface=surface, reference=reference)
    with schedule_path.with_name('calibration.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['pass', 'linear_t', 'calibrated_t', 'linear_progress', 'estimated_raw_loss_effect',
                         'target_progress', 'calibrated_progress_on_linear_inputs'])
        for i, j in enumerate(chosen):
            progress = [base[i] - input_mass[i], excess[i], target[i] - input_mass[i],
                        outcomes[i, j] - input_mass[i]]
            writer.writerow([i + 1, float(clocks[i]), float(clocks[j]),
                             *[f'{value:.9g}' if i else '' for value in progress]])
    print(f'Selected lower t on {np.count_nonzero(chosen != np.arange(STEPS))}/{STEPS} passes', flush=True)


@torch.no_grad()
def measure(model, tokenizer, rows, mix, only, name, fit_name, schedule_path):
    prefix = tokenizer.prompt_len
    # Dimensions are puzzle, pass, input domain, model, statistic.
    result = np.zeros((len(rows), len(PROBE_PASSES), len(DOMAINS), len(ARMS), len(STATS)), dtype=np.float32)
    inputs = np.zeros((len(rows), len(PROBE_PASSES), len(DOMAINS)), dtype=np.float32)
    calibrated = np.zeros((len(rows), len(PROBE_PASSES), len(STATS)), dtype=np.float32)
    accuracy = np.zeros((len(rows), STEPS, len(ARMS)), dtype=bool)
    exact_sample = np.zeros((len(rows), len(ARMS)), dtype=bool)
    torch.manual_seed(SAMPLING_SEED)
    noise_rng = torch.Generator(device=DEVICE).manual_seed(SAMPLING_SEED + 921)
    mapped_clocks = np.array(json.loads(schedule_path.read_text()), dtype=np.float32)
    assert mapped_clocks.shape == (STEPS,)
    embedding = model.backbone.vocab_embed.matrix.double()
    gram = (embedding @ embedding.T) / embedding_scale(embedding)**2
    dt = model.config.algo.dt
    for start in range(0, len(rows), EVAL_BATCH):
        batch = slice(start, start + EVAL_BATCH)
        clean, valid, blank = tensors(rows[batch], tokenizer)
        answer = clean[:, prefix:]
        state = start_run(model, clean, prefix)
        clocks = state.timesteps[:STEPS].cpu().numpy()
        trajectories = [state.trajectory] * 3
        noise = torch.rand(clean.shape, device=DEVICE, generator=noise_rng)
        tokens = torch.randint(model.vocab_size, clean.shape, device=DEVICE, generator=noise_rng)
        rollout_correct = torch.empty((len(clean), STEPS, len(ARMS)), dtype=torch.bool, device=DEVICE)
        fixed = torch.empty((len(clean), len(PROBE_PASSES), len(DOMAINS), len(ARMS), len(STATS)), device=DEVICE)
        clock_probe = torch.empty((len(clean), len(PROBE_PASSES), len(STATS)), device=DEVICE)
        prior = torch.empty((len(clean), len(PROBE_PASSES), len(DOMAINS)), device=DEVICE)
        all_backbones = (model.backbone, mix, only)
        lookup = {int(s) - 1: i for i, s in enumerate(PROBE_PASSES)}

        for i, clock in enumerate(state.timesteps[:STEPS]):
            sigma = scalar_sigma(model, clock, len(clean))
            rollout_input = trajectories[0]
            logits, base_logp, trajectories[0] = predict(model.backbone, rollout_input, sigma, update=True)
            base_pred = probabilities(logits, prefix)
            rollout_correct[:, i, 0] = (top_token(base_pred) == answer).all(-1)
            rollout_logp = [base_logp]
            if not i:
                trajectories[1:] = [trajectories[0]] * 2  # identical prior and first pass
                rollout_correct[:, i, 1:] = rollout_correct[:, i, :1]
            else:
                for j, backbone in enumerate(all_backbones[1:], start=1):
                    logits, logp, trajectories[j] = predict(backbone, trajectories[j], sigma, update=True)
                    rollout_correct[:, i, j] = (top_token(logits[:, prefix:]) == answer).all(-1)
                    rollout_logp.append(logp)

            if i in lookup:
                k = lookup[i]
                prior[:, k, 0] = true_mass(previous, answer, blank)
                for j, backbone in enumerate(all_backbones):
                    if not j:
                        pred = base_pred
                    else:
                        logits, _, _ = predict(backbone, rollout_input, sigma)
                        pred = probabilities(logits, prefix)
                    fixed[:, k, 0, j] = metrics(pred, previous.exp(), answer, blank, gram)
                if mapped_clocks[i] < clocks[i]:
                    mapped_sigma = scalar_sigma(model, float(mapped_clocks[i]), len(clean))
                    logits, _, _ = predict(model.backbone, rollout_input, mapped_sigma)
                    clock_probe[:, k] = metrics(probabilities(logits, prefix), previous.exp(), answer, blank, gram)
                else:
                    clock_probe[:, k] = fixed[:, k, 0, 0]

                proposal_clock = torch.clamp(clock + dt, max=1)
                proposal_sigma, time_rows = sampler_sigma(model, proposal_clock, len(clean))
                noisy = corrupt(clean, valid, noise, tokens, model.noise(time_rows)[1])
                raw = LAWTrajectory(noisy, valid, True, None)
                logits, _, carried = predict(model.backbone, raw, proposal_sigma, update=True)
                training_input = probabilities(logits, prefix)
                prior[:, k, 1] = true_mass(training_input, answer, blank)
                for j, backbone in enumerate(all_backbones):
                    logits, _, _ = predict(backbone, carried, sigma)
                    fixed[:, k, 1, j] = metrics(probabilities(logits, prefix), training_input.exp(), answer, blank, gram)
            previous = base_pred

        rng = torch.cuda.get_rng_state()
        for j, logp in enumerate(rollout_logp):
            torch.cuda.set_rng_state(rng)
            sampled = sample_categorical(logp[:, prefix:].exp())
            exact_sample[batch, j] = (sampled == answer).all(-1).cpu().numpy()
        accuracy[batch] = rollout_correct.cpu().numpy()
        result[batch] = fixed.cpu().numpy()
        calibrated[batch] = clock_probe.cpu().numpy()
        inputs[batch] = prior.cpu().numpy()
        print(f'measurement {min(start + EVAL_BATCH, len(rows))}/{len(rows)}', flush=True)
    np.savez_compressed(WORK / f'{name}.npz', t=clocks, passes=PROBE_PASSES, metrics=result,
                        inputs=inputs, accuracy=accuracy, sampled=exact_sample, fit_name=fit_name,
                        calibrated=calibrated, mapped_clocks=mapped_clocks,
                        statistic=STATS, domain=DOMAINS, arm=ARMS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('calibrate', 'measure'))
    parser.add_argument('--fit-name', default='fit')
    parser.add_argument('--name', default='measurement')
    parser.add_argument('--schedule', type=Path, default=Path(__file__).with_name('schedule.json'))
    args = parser.parse_args()
    started = time.monotonic()
    model, tokenizer, dataset = load_study()
    mix, only = paired_models(model, args.fit_name)
    if args.action == 'calibrate':
        rows = dataset['validation'][:CALIBRATION_ROWS]['input_ids']
        calibrate(model, tokenizer, rows, mix, only, args.schedule)
    else:
        rows = dataset['validation'][CALIBRATION_ROWS:CALIBRATION_ROWS + TEST_ROWS]['input_ids']
        measure(model, tokenizer, rows, mix, only, args.name, args.fit_name, args.schedule)
    print(f'{args.action}: {time.monotonic() - started:.1f} s', flush=True)
