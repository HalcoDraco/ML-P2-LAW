"""Replay the team's Maze 75/25 On-policy fine-tune with one of three on-policy targets, and evaluate each variant on one GPU.

The recipe is the On-policy run of law_refinement.training.run (key TRAIN); only the loss of the on-policy
(uniform-prior rollout) updates changes, through maze_paths.path_loss. Run as
`python -m law_refinement.training.post_training.maze --output DIR [--variants reference nearest semantic]`.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

from law_refinement.common import registry
from law_refinement.paths import DATA_CACHE, LAB, SHIMS
from law_refinement.training import run as launcher  # the team's training launcher (recipes and runtime configs)

TRAIN = "training/maze/maze-mixed-multinomial/36143016-maze-denoise75-prior25-linear32"
EVAL = "evaluation/maze/recent-training-eval-uQ15YI/36143016-official-800"
VARIANTS = ("reference", "nearest", "semantic")


def model_type(base, variant, fraction):
    import torch
    from .maze_paths import path_loss

    class MazeLAW(base):
        def __init__(self, config, tokenizer):
            super().__init__(config, tokenizer)
            # Same shuffled two-pass / multinomial mix, also for shorter budgets.
            n = config.trainer.max_steps
            count = round(n * fraction)
            order = torch.randperm(n, generator=torch.Generator().manual_seed(config.seed + 1))
            self._mixed_updates = (1 + (order >= n - count).long()).tolist()

        def _pass_loss(self, log_p, xt, x0, alpha, dalpha, valid_tokens):
            if self._mixed_update == 2 and variant != "reference":
                return path_loss(log_p, x0, valid_tokens, variant)
            return super()._pass_loss(log_p, xt, x0, alpha, dalpha, valid_tokens)

    return MazeLAW


def config(args, directory, checkpoint=None, nfe=None):
    key = TRAIN if nfe is None else EVAL
    cfg, record = launcher.recipe(key)
    launcher.runtime_config(cfg, record, directory, checkpoint)
    cfg["seed"] = args.seed
    cfg["wandb"] = None
    cfg["callbacks"].pop("learning_rate_monitor", None)
    cfg["data"]["cache_dir"] = str(args.cache.resolve())
    cfg["loader"]["num_workers"] = args.workers
    if nfe is not None:
        cfg["sampler"]["steps"] = nfe
        cfg["maze"]["batch_size"] = args.eval_batch
        return cfg
    cfg["training"]["finetune_path"] = str(args.checkpoint.resolve())
    cfg["trainer"]["max_steps"] = args.steps
    cfg["loader"].update(batch_size=args.microbatch, global_batch_size=args.batch)
    cfg["optim"]["lr"] = args.lr
    cfg["algo"]["mixed_prior_percent"] = 100 * args.on_policy
    cfg["lr_scheduler"]["num_warmup_steps"] = args.warmup
    cfg["checkpointing"].update(
        save_dir=str(directory), resume_ckpt_path=str(directory / "checkpoints/last.ckpt")
    )
    # One rolling recovery point and one final checkpoint instead of every epoch.
    rolling = cfg["callbacks"]["checkpoint_every_n_steps"]
    rolling.update(save_top_k=0, save_last=True, every_n_train_steps=args.save_every)
    return cfg


def worker(directory, variant):
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(SHIMS), str(LAB)]  # flash-attn stand-in, then the lab's modules (main, algo)
    os.chdir(directory)
    import main as lab

    if variant != "eval":
        import algo
        from law_refinement.training import rollout

        fraction = yaml.safe_load(Path("recipe.yaml").read_text())["algo"]["mixed_prior_percent"] / 100
        algo.LAW = model_type(rollout.mixed_model(25, "maze", True), variant, fraction)
    sys.argv = [
        "main.py",
        "--config-path",
        str(directory),
        "--config-name",
        "recipe",
        f"hydra.run.dir={directory}",
        "hydra.job.chdir=true",
    ]
    lab.main()


def execute(directory, variant, cfg):
    directory.mkdir(parents=True, exist_ok=True)
    recipe = directory / "recipe.yaml"
    if recipe.exists() and yaml.safe_load(recipe.read_text()) != cfg:
        raise ValueError(f"Different recipe already exists in {directory}")
    recipe.write_text(yaml.safe_dump(cfg, sort_keys=False))
    env = dict(os.environ, HF_HOME=str(directory.parent / "hf"), WANDB_MODE="disabled")
    env.pop("OPENAI_API_KEY", None)
    subprocess.run(
        [sys.executable, "-B", "-m", __spec__.name, "_worker", str(directory), variant],
        check=True,
        env=env,
    )


def run(args):
    if (
        not 0 <= args.on_policy <= 1
        or args.lr <= 0
        or args.warmup < 0
        or min(
            args.steps, args.batch, args.microbatch, args.eval_batch, args.save_every, *args.eval_steps
        )
        < 1
        or args.batch % args.microbatch
    ):
        raise ValueError("Invalid budget, learning rate, mixture or batch sizes")
    out = args.output.resolve()
    if not args.dry_run and not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    for variant in args.variants:
        rows = []
        folder = out / variant
        cfg = config(args, folder)
        if args.dry_run:
            print(
                variant,
                cfg["training"]["finetune_path"],
                args.steps,
                "updates,",
                round(args.steps * args.on_policy),
                "on-policy, eval",
                args.eval_steps,
            )
            continue
        if folder.exists() and not args.resume:
            raise FileExistsError(f"{folder} already exists. Use --resume for the same recipe.")
        final = folder / "checkpoints"
        pattern = f"*-{args.steps}.ckpt"
        if not any(final.glob(pattern)):
            execute(folder, variant, cfg)
        elif yaml.safe_load((folder / "recipe.yaml").read_text()) != cfg:
            raise ValueError("Saved training config differs")
        (checkpoint,) = final.glob(pattern)
        for nfe in args.eval_steps:
            dest = folder / f"eval-{nfe}"
            result = dest / "results.json"
            ev = config(args, dest, checkpoint, nfe)
            if not result.exists():
                execute(dest, "eval", ev)
            elif yaml.safe_load((dest / "recipe.yaml").read_text()) != ev:
                raise ValueError("Saved evaluation config differs")
            r = json.loads(result.read_text())
            rows.append(
                dict(
                    variant=variant,
                    nfe=nfe,
                    seed=args.seed,
                    n=r["num_total"],
                    solved=r["valid_solution_accuracy"],
                    exact=r["accuracy"],
                )
            )
        with (folder / "summary.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        worker(Path(sys.argv[2]), sys.argv[3])
    else:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--output", required=True, type=Path)
        p.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
        p.add_argument(
            "--checkpoint",
            type=Path,
            default=registry.get("maze-hard").checkpoint,  # the released Maze-Hard rho2 seed1 EMA
        )
        p.add_argument("--cache", type=Path, default=DATA_CACHE)
        p.add_argument("--steps", type=int, default=60276)
        p.add_argument("--warmup", type=int, default=1884)
        p.add_argument("--lr", type=float, default=3e-4)
        p.add_argument("--on-policy", type=float, default=0.25)
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--batch", type=int, default=256)
        p.add_argument("--microbatch", type=int, default=256)
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--save-every", type=int, default=4000)
        p.add_argument("--eval-batch", type=int, default=32)
        p.add_argument("--eval-steps", type=int, nargs="+", default=[4, 16, 800])
        p.add_argument("--resume", action="store_true")
        p.add_argument("--dry-run", action="store_true")
        run(p.parse_args())
