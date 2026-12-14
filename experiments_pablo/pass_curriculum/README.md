# LAW training with a changing pass count

All runs start from random weights and use training seed 1. Hard Sudoku follows the released cross-entropy recipe with a 10% single-pass share, 15,385 updates, and $\delta=1/180$. Maze-Hard follows the released NELBO recipe with a 25% single-pass share, 80,000 updates, and $\delta=1/800$. Both use batch 256, carry-temperature regularization $\rho=2$, last-pass loss, and the lab's optimizer, 2,500-update warmup, and EMA. The recipes come from the released Hydra overrides. Jacobo's `train_law` experiments establish how to plug a training subclass into the lab entry point and provide rough runtime measurements for the resource request. [LAW paper §3.2 and Supplement B](../../related_work/2610.30068.pdf) · [Released recipes](../../hf/LAW-cs433/README.md) · [Jacobo's training experiments](../../MAZE_SUDOKU_EXPERIMENTS.md)

Training draws a corrupted sequence $z_t$. The first pass takes $E(z_t)$, which contains a mixture of clean and uniformly replaced tokens determined by $t$. Subsequent passes take the detached expected embedding $c=\hat p E$ from the preceding pass with time decreased by $\delta$. For pass count $M$, only the last pass receives a loss and gradients. The subclass selects $M$ for the current optimizer update and uses the lab implementation for corruption, carries, time, and loss.

## Schedules and compute

Let $u=i/(N-1)$ be progress through the $N$ optimizer updates, indexed by $i=0,\ldots,N-1$. The first-pass probability is $P(M=1)$.

| Variant | Hard Sudoku $P(M=1)$ at start, halfway, end | Maze-Hard $P(M=1)$ at start, halfway, end | Conditional multi-pass count |
|---|---|---|---|
| 1. Linear to the end | 20.01%, 10.00%, 0% | 50%, 25%, 0% | $M=2$ |
| 2. Exponential segments | 50%, 5%, 0% | 50%, 12.5%, 0% | $M=2$ |
| 3. Linear to halfway | 40.01%, 0%, 0% | 100% (rounded), 0%, 0% | $M=2$ |
| 4. Linear to halfway with longer chains | 44.82%, 0%, 0% | 100%, 0%, 0% | $M\in\{2,3,4\}$ |

Variant 2 uses two joined exponential segments. A single exponential fixed at the requested start and midpoint would average 10.75% on Sudoku and 16.91% on Maze and would end above zero. Each segment interpolates its endpoints with the same fitted curvature. If $v$ is progress within a segment, the weight on its starting value is $1-\operatorname{expm1}(kv)/\operatorname{expm1}(k)$. Fitting $k$ on the discrete optimizer-step grid gives the required first-pass count and lets Maze decrease more slowly near the start.

In variant 4, $P(M=2,3,4\mid M>1)$ interpolates linearly from $(1,0,0)$ to $(0.6,0.3,0.1)$ at halfway and then to $(1/3,1/3,1/3)$ at the end. Keeping Maze's 20,000 first-pass updates in its shorter run requires a plateau at 100% until about 5.7% of the run. The ramp reaches zero at halfway.

Supplement B counts one forward as $F$ and one backward as $2F$. With gradients only through the final pass, an update of depth $M$ costs $(M+2)F$. The integer reference rounds Sudoku's 1,538.5 expected single-pass updates to 1,539, giving $60{,}001F$ versus the paper's nominal $60{,}000F$. Maze uses $300{,}000F$. Variant 4 solves for the shorter run before training based on the expected cost of its changing distribution. Seeded, quota-constrained sampling fixes both the absolute first-pass count and the total forward-equivalent count. The lab's last batch in each epoch is shorter than 256. Weighting those updates by the number of examples processed puts all eight seed-1 schedules within 0.01% of their corresponding reference estimate.

| Task | Variants | Optimizer updates | $M=1$ | $M=2$ | $M=3$ | $M=4$ | Compute |
|---|---|---:|---:|---:|---:|---:|---:|
| Hard Sudoku | 1–3 | 15,385 | 1,539 | 13,846 | 0 | 0 | $60{,}001F$ |
| Hard Sudoku | 4 | 13,733 | 1,539 | 7,366 | 3,048 | 1,780 | $60{,}001F$ |
| Maze-Hard | 1–3 | 80,000 | 20,000 | 60,000 | 0 | 0 | $300{,}000F$ |
| Maze-Hard | 4 | 71,860 | 20,000 | 28,207 | 14,746 | 8,907 | $300{,}000F$ |

## Run on sciCORE

Use the existing datasets and environment. Source `scripts/scicore/env.sh` and invoke the study from the repository root. `schedule.py` prints the budgets for any task and variant. `train.py … --compose` resolves the Hydra configuration without starting training. The pilot exercises all four training depths at batch 256, measures runtime and peak A100 memory, and evaluates the released seed-1 checkpoints. Each completed training job evaluates its final EMA checkpoint on the complete validation set at $T=1$. Sudoku uses exact solution match on 2,000 puzzles at 180 NFE. Maze uses valid shortest path on 1,000 mazes at 800 NFE. The pilot and training jobs use the same A100 40 GB hardware and evaluation seed and batches.

With Pablo's confirmation, submit the pilot first. Submit the training arrays after reviewing the pilot's finite-loss, memory, and timing checks. The arrays limit concurrent trials to two per task. All jobs use account `boguno0000`, partition `a100`, one A100, eight CPUs, and 32 GB of host memory. [Cluster procedures](../../AGENT_DOCUMENTATION.md#10-scicore-the-a100-cluster-of-the-university-of-basel) · [Confirmation rules](../AGENTS.md#pablos-compute-clusters)

```bash
source scripts/scicore/env.sh
study=experiments_pablo/pass_curriculum
.venv/bin/python "$study/schedule.py" sudoku 4
.venv/bin/python "$study/train.py" maze 4 .cache/pass_curriculum/compose --compose
mkdir -p .cache/slurm
sbatch --parsable --job-name=law-pass-pilot --qos=a100-30min --time=00:30:00 "$study/train.sbatch" pilot
sbatch --parsable --job-name=law-pass-sudoku --qos=a100-6hours --time=04:00:00 --array=1-4%2 "$study/train.sbatch" sudoku
sbatch --parsable --job-name=law-pass-maze --array=1-4%2 "$study/train.sbatch" maze
```

Outputs live in `.cache/pass_curriculum/`, with one directory per run and one log per Slurm job in `.cache/slurm/`. Each run saves `schedule.json` with every scheduled depth and its hash, the resolved Hydra config and Lightning CSV logs under `train/`, periodic `last.ckpt`, `final.ckpt`, and the lab's `eval/results.json`. The pilot also writes `timing.json` for each task.

For an approved restart, pass the task, variant, and existing run's absolute path to the job script. The wrapper checks the pass schedule and selects the newest periodic `last*.ckpt` or Lightning on-demand `hpc_ckpt_*.ckpt`. It restores the optimizer, learning-rate scheduler, EMA, and global optimizer step, then continues the pass schedule from that step. Updates after the saved step are repeated, and a resumed single-device run may see a different data shuffle. The study can hold unstarted array tasks in Slurm while releasing the running allocations after checkpointing.

For a continuation with a short wall time, submit with `--no-requeue --signal=B:USR1@60`. The batch shell forwards Slurm's warning to the trainer, which saves a full `hpc_ckpt_*.ckpt` before the allocation ends. [Slurm options](https://slurm.schedmd.com/sbatch.html)
