"""Train LAW from scratch with a pass curriculum, through the lab's Hydra entry point (external/law/main.py).

The run follows the lab's released recipe of the task (configs/training/pass_curriculum/<task>_overrides.yaml) and
changes only the pass count M of each optimizer update: a subclass of the lab's LAW model replaces its random draw of
M (_sample_pass_count) with the update's entry of the schedule built by schedule.py. Corruption, carries, time,
loss, optimizer, warmup and EMA stay the lab's. Each checkpoint stores the schedule's SHA-256, and a resumed run
checks it.

    python -m law_refinement.training.pass_curriculum.train <sudoku|maze> <1-4|pilot> [<run folder>] [--seed 1]
        [--resume] [--compose]

The run folder (default outputs/training/pass_curriculum/<task>-v<variant>-seed<seed>) gets schedule.json (every
scheduled depth and its hash), and under train/ the resolved Hydra config, Lightning's CSV logs, the periodic
checkpoints/last.ckpt and checkpoints/final.ckpt. --compose prints the resolved Hydra config and stops: it needs no
GPU and no dataset. --resume continues the run in an existing folder from its newest periodic (last*.ckpt) or
on-demand (hpc_ckpt_*.ckpt) checkpoint, restoring optimizer, learning-rate scheduler, EMA and global step; the
schedule continues from that step. The variant `pilot` runs 96 updates that cycle through M = 1, ..., 4 and writes
timing.json (seconds per update for each M, peak GPU memory). Training needs one A100 GPU and the lab's dataset in
data_cache/ (scripts/training/pass_curriculum.sbatch).
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

from law_refinement.paths import CONFIGS, DATA_CACHE, LAB, OUTPUTS, ROOT, SHIMS
from law_refinement.training.pass_curriculum.schedule import REFERENCES, build_schedule


RECIPES = CONFIGS / 'training' / 'pass_curriculum'  # the lab's released Hydra overrides, one file per task
RUNS = OUTPUTS / 'training' / 'pass_curriculum'
DATASET = {
    'sudoku': 'sudoku_hard_train48000_valid2000_seed42',
    'maze': 'maze_hrmhard_twocopy_grid20_rating71_train1000_valid1000_seed42',
}


def training_overrides(task, steps, seed, output, resume_checkpoint):
    """The Hydra overrides of a run: the released recipe, with this run's updates, callbacks and folders."""
    import yaml

    released = yaml.safe_load((RECIPES / f'{task}_overrides.yaml').read_text())
    overrides = dict(item.split('=', 1) for item in released)
    overrides.pop('checkpointing.resume_ckpt_path', None)
    overrides.update({
        'data.cache_dir': str(DATA_CACHE),
        'seed': seed,
        'trainer.max_steps': steps,
        '+trainer.enable_progress_bar': 'false',
        'loader.num_workers': 4,
        'training.finetune_path': "''",
        # Placeholder that allows M up to 4: the scheduled subclass below chooses M.
        'algo.pass_count_probabilities': '[0.25,0.25,0.25,0.25]',
        'callbacks': '[checkpoint_every_n_steps,checkpoint_at_max_steps,learning_rate_monitor]',
        'callbacks.checkpoint_every_n_steps.save_top_k': 0,
        'callbacks.checkpoint_every_n_steps.save_last': 'true',
        '+callbacks.checkpoint_at_max_steps.filename': 'final',
        'checkpointing.save_dir': str(output / 'train'),
        'checkpointing.resume_from_ckpt': str(resume_checkpoint is not None).lower(),
        'hydra.run.dir': str(output / 'train'),
    })
    if resume_checkpoint is not None:
        overrides['checkpointing.resume_ckpt_path'] = str(resume_checkpoint)
    return [f'{key}={value}' for key, value in overrides.items()]


def latest_checkpoint(train_dir):
    """The newest periodic (last*.ckpt) or on-demand Slurm (hpc_ckpt_*.ckpt) checkpoint of a run, or None."""
    periodic = (train_dir / 'checkpoints').glob('last*.ckpt')
    on_demand = train_dir.glob('hpc_ckpt_*.ckpt')
    return max([*periodic, *on_demand], key=lambda path: path.stat().st_mtime_ns, default=None)


def scheduled_law(base, passes, digest):
    """Subclass the lab's LAW model so that update i runs passes[i] passes, and tie its checkpoints to the schedule."""
    class ScheduledLAW(base):
        def _sample_pass_count(self):
            return passes[self.trainer.global_step]

        def on_save_checkpoint(self, checkpoint):
            super().on_save_checkpoint(checkpoint)
            checkpoint['pass_curriculum_sha256'] = digest

        def on_load_checkpoint(self, checkpoint):
            if checkpoint.get('pass_curriculum_sha256') != digest:
                raise ValueError('Checkpoint was trained with a different pass schedule')
            super().on_load_checkpoint(checkpoint)

    return ScheduledLAW


def use_csv_logger(lab, output):
    # The lab entry point creates a WandbLogger. Keep its logging callbacks, with
    # Lightning's built-in CSV logger instead (no W&B account needed).
    def csv_logger(**_):
        return lab.L.pytorch.loggers.CSVLogger(save_dir=output / 'train', name='metrics')

    lab.L.pytorch.loggers.WandbLogger = csv_logger


def pilot_callback(base, torch, passes, output):
    """Extend the lab's throughput callback to time each update by its pass count and stop on a non-finite loss."""
    class PilotTiming(base):
        def __init__(self, log_every_n_batches):
            super().__init__(log_every_n_batches)
            self.durations = defaultdict(list)

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            super().on_train_batch_start(trainer, pl_module, batch, batch_idx)
            torch.cuda.synchronize()
            self.started = time.perf_counter()

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            torch.cuda.synchronize()
            step = trainer.global_step - 1
            if not torch.isfinite(outputs['loss']).item():
                raise RuntimeError(f'Non-finite training loss at update {step + 1}')
            if step >= 16:
                self.durations[passes[step]].append(time.perf_counter() - self.started)
            super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)

        def on_train_end(self, trainer, pl_module):
            report = {
                'mean_seconds_per_update_by_pass': {
                    m: statistics.mean(samples) for m, samples in sorted(self.durations.items())
                },
                'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
                'gpu': torch.cuda.get_device_name(),
            }
            (output / 'timing.json').write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps(report), flush=True)

    return PilotTiming


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('task', choices=REFERENCES)
    parser.add_argument('variant', choices=['1', '2', '3', '4', 'pilot'])
    parser.add_argument('output', type=Path, nargs='?',
                        help='run folder (default outputs/training/pass_curriculum/<task>-v<variant>-seed<seed>)')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--compose', action='store_true', help='print the resolved Hydra config and stop')
    args = parser.parse_args()
    output = (args.output or RUNS / f'{args.task}-v{args.variant}-seed{args.seed}').resolve()
    if not output.is_relative_to(ROOT) or output == ROOT:
        parser.error('Choose a run directory within the project')

    pilot = args.variant == 'pilot'
    if pilot:
        # Rotate the order so every depth sees Maze's last, smaller batch equally often.
        passes = [1 + (i + i // 4) % 4 for i in range(96)]
        summary = dict(task=args.task, variant='pilot', seed=args.seed, updates=len(passes))
    else:
        passes, summary = build_schedule(args.task, int(args.variant), args.seed)

    digest = hashlib.sha256(bytes(passes)).hexdigest()
    summary['schedule_sha256'] = digest
    schedule_file = output / 'schedule.json'
    checkpoint_dir = output / 'train/checkpoints'
    resume_checkpoint = None
    if args.resume:
        saved = json.loads(schedule_file.read_text())
        if any(saved[key] != summary[key] for key in ('task', 'variant', 'seed', 'schedule_sha256')):
            raise ValueError('Run directory contains a different pass schedule')
        if not args.compose and (checkpoint_dir / 'final.ckpt').is_file():
            return
        resume_checkpoint = latest_checkpoint(output / 'train')
        if resume_checkpoint is None:
            raise FileNotFoundError(f'No training checkpoint in {output / "train"}')

    sys.path[:0] = [str(LAB), str(SHIMS)]  # the lab's modules (not a package), then the flash-attn stand-in
    import main as lab

    sys.argv = [str(LAB / 'main.py'), *training_overrides(
        args.task, len(passes), args.seed, output, resume_checkpoint)]
    if args.compose:
        sys.argv += ['--cfg', 'job', '--resolve']
        lab.main()
        return

    import torch

    if torch.cuda.device_count() != 1 or 'A100' not in torch.cuda.get_device_name():
        raise RuntimeError('Training requires one visible A100 GPU')
    for split in ('train', 'validation'):
        path = DATA_CACHE / DATASET[args.task] / split / 'state.json'
        if not path.is_file():
            raise FileNotFoundError(f'Prepare the lab dataset on a CPU node before training: {path}')

    if not args.resume:
        output.mkdir(parents=True, exist_ok=False)
        schedule_file.write_text(json.dumps(summary | {'pass_counts': passes}, indent=2) + '\n')

    print(json.dumps(summary), flush=True)
    use_csv_logger(lab, output)
    lab.algo.LAW = scheduled_law(lab.algo.LAW, passes, digest)
    if pilot:
        lab.ThroughputCallback = pilot_callback(lab.ThroughputCallback, torch, passes, output)
    lab.main()
    if not (checkpoint_dir / 'final.ckpt').is_file():
        raise RuntimeError('Training terminated without its final checkpoint')


if __name__ == '__main__':
    main()
