# LAW training strategies and results

Snapshot on 3 December 2026. Results use one training seed and sampling seed 1. Scores count complete solved problems.

The strongest new Sudoku run reaches **95.70% at 180 NFE**, against **95.95% for the released control**, a difference of five puzzles out of 2,000. The first Maze rollout reaches **70.50% at 800 NFE**, against **86.40% for the released control**. Further training seeds are needed to assess the stability of these differences.

[All 38 evaluation conditions in W&B](https://forge.coreweave.com/wandb/jacoboromerodiaz-epfl/law/runs/36f0t46x)

## Common setup

| Task | Training / validation examples | Backbone | Sequence length | Global batch |
| --- | --- | --- | --- | --- |
| Sudoku-Hard | 48,000 / 2,000 | 8 DiT blocks, width 512, 8 heads | 180 | 256 |
| Maze-Hard | 1,000 / 1,000 | 8 DiT blocks, width 256, 8 heads | 800 | 256 |

Maze uses 20 by 20 grids. Its evaluation accepts any shortest route preserving the maze. Sudoku requires the full solution to match. New models start from random weights with training seed 1. Training uses BF16, the lab optimizer, maximum learning rate 0.0003 and EMA.

Temperature regularization has $\rho=2$. Each example draws T with equal probability from $U[0.5,1]$ or $U[1,2]$, reusing it during its trajectory. Temperature changes the expected embeddings passed forward. CE uses untempered logits. Prompt positions remain fixed to their clean embeddings.

## Multinomial rollout training

The answer block starts with uniformly random tokens $z_1$, while the problem statement is fixed. Let $c_0=E(z_1)$. At pass j,

$$
h_j=f_\theta(c_{j-1},t_j),\qquad
\hat p_j=\operatorname{softmax}(g(h_j)/T),\qquad c_j=\hat p_jE.
$$

An optimizer update samples a depth M. The first M-1 backbone passes run without gradient tracking, following the lab's stop-gradient implementation. The loss supervises the clean answer at pass M and the rollout stops there. The parameters stay fixed within this rollout.

The grid has a fixed length K. Sampling M selects a prefix. Each pass index always has the same time, with

$$
t_j^{\mathrm{linear}}=1-\frac{j-1}{K-1},\qquad
t_j^{\mathrm{log}}=\frac{101^{(K-j)/(K-1)}-1}{100},\quad j=1,\ldots,K.
$$

Both grids include 1 and 0. The logarithmic curve uses a chosen scale of 100.

The default distribution assigns 10% to M=1, 50% to M=2, and 40% across m=3,...,K with weights proportional to $\log((m+1)/m)$. A linearly decreasing tail uses weights K-m+1. The uniform variant assigns 1/K to each depth. The 20/30 variant assigns 20% to M=1, 30% to M=2 and 50% to the linear tail.

## Persistent states

A pool of 256 slots retains the example, target, expected embedding, temperature and age across optimizer updates. Each update performs one forward, one CE loss and one backward. The output state is detached and saved before updating the parameters. The next pass therefore receives a state produced by the preceding parameter version.

For lifetime K, time descends linearly from 1 to 0 over K passes. At the end of its lifetime, a slot receives a fresh example and prior. Shortened prefixes in the first pool cycle establish staggered replacement phases. Subsequent trajectories last K steps. Checkpoints include the pool states and ages.

At 20,000 Sudoku updates, lifetimes 8, 16 and 32 initiate approximately 640,000, 320,000 and 160,000 trajectories. These represent roughly 13.3, 6.7 and 3.3 passes over the training examples, with repeated supervision along each trajectory.

## Compute accounting

The paper approximates one forward as F and one backward as 2F. Our multinomial update costs $(E[M]+2)F$, and a persistent update costs about 3F. This approximation omits implementation overhead and the small additional cost of constructing the stored carry.

The reference budgets are $15,385\times3.9F$ for Sudoku and $80,000\times3.75F$ for Maze. The tables use each task's budget. The initial Sudoku pilot at 10,000 updates is about 2.2% above its matched target. The initial Maze checkpoint at 48,000 updates is about 1.9% below its matched target.

## Completed Sudoku results

All entries use the same 2,000 validation puzzles, EMA weights, sampling seed 1, batch 32, FP32 on Titan GPUs and T=1. The official sampler uses its original approximately linear time grid. The last column evaluates each new model on its training grid at its own length. The control is additionally evaluated on the logarithmic 16-time grid.

| Training | Updates | Official 16 NFE | Official 180 NFE | Additional grid |
| --- | --- | --- | --- | --- |
| Released control | 15,385 | 95.60% | 95.95% | 94.35% at 16 log NFE |
| Initial multinomial, log 16 | 10,000 | 89.90% | 95.05% | 93.10% at 16 NFE |
| Multinomial, linear 32 | 7,586 | 94.15% | 95.70% | 95.35% at 32 NFE |
| Multinomial, log 32 | 7,586 | 86.65% | 92.25% | 92.20% at 32 NFE |
| Uniform M, log 16 | 5,714 | 78.00% | 86.70% | 84.00% at 16 NFE |
| Linear tail 10/50, log 16 | 9,945 | 75.90% | 84.25% | 83.35% at 16 NFE |
| Linear tail 20/30, log 16 | 9,278 | 89.85% | 93.15% | 92.60% at 16 NFE |
| Persistent 8, linear | 20,000 | 93.75% | 95.20% | 92.95% at 8 NFE |
| Persistent 16, linear | 20,000 | 94.70% | 94.80% | 94.65% at 16 NFE |
| Persistent 32, linear | 20,000 | 92.90% | 92.40% | 92.75% at 32 NFE |

The linear-32 model solves 1,914 puzzles at 180 NFE, against 1,919 for the released control. Persistent 16 is the strongest new model at 16 official NFE, with 1,894 correct against 1,912 for the control.

### Warmup and completed follow-up training

Every original training in the table used 2,500 warmup updates.

| Training | Warmup fraction |
| --- | --- |
| Released control | 16.25% |
| Initial multinomial, log 16 | 25.00% |
| Multinomial, linear 32 | 32.96% |
| Multinomial, log 32 | 32.96% |
| Uniform M, log 16 | 43.75% |
| Linear tail 10/50, log 16 | 25.14% |
| Linear tail 20/30, log 16 | 26.95% |
| Persistent 8, linear | 12.50% |
| Persistent 16, linear | 12.50% |
| Persistent 32, linear | 12.50% |

Two fresh seed-1 follow-ups use warmup equal to 16.25% of the update budget. Training has completed and its metrics are synchronized. Validation scores for these checkpoints remain pending.

| Follow-up | Updates | Warmup updates | Job | Training metrics |
| --- | --- | --- | --- | --- |
| Multinomial linear 32 | 7,586 | 1,233 | 35288878 | [W&B](https://forge.coreweave.com/wandb/jacoboromerodiaz-epfl/law/runs/nzh6ggxr) |
| Persistent 8, linear | 20,000 | 3,250 | 35288879 | [W&B](https://forge.coreweave.com/wandb/jacoboromerodiaz-epfl/law/runs/ajybn482) |

Persistent 8 increases warmup from its previous 12.50%. The uniform-M run spent 43.75% of its updates in warmup, a potential confound in interpreting its accuracy.

## Completed Maze results

The initial multinomial model uses a logarithmic 16-time grid and CE. The released control uses the paper's NELBO recipe. The comparison therefore changes the loss and the state-generation procedure.

Both use all 1,000 validation mazes, EMA, seed 1, batch 32, BF16 on the same RTX 4090 and T=1. Scores count valid shortest routes that preserve the maze.

| Sampling schedule | Initial multinomial | Released control |
| --- | --- | --- |
| Official, 4 NFE | 59.30% | 84.60% |
| Official, 16 NFE | 68.70% | 86.30% |
| Official, 800 NFE | 70.50% | 86.40% |
| Logarithmic, 16 NFE | 68.70% | 86.50% |

At 800 NFE, the models solve 705 and 864 mazes respectively. Every prompt is preserved. Among the multinomial model's 295 failures, all output maze structures, endpoints and walls remain correct. There are 137 disconnected outputs and 99 connected outputs requiring more moves than a shortest route. Across failures, 203 mark too many route cells and 78 too few. These error checks overlap.

The validator accepts alternative shortest routes, so the deficit includes actual path-validity errors.

### Linear-time Maze runs in progress

These seed-1 experiments use CE, linear time, rho=2 and the original Maze warmup of 2,500 updates. They are running at the snapshot time and have no final validation scores yet. Their W&B group is maze-linear-original-warmup.

| Training | Updates | Warmup fraction | Job |
| --- | --- | --- | --- |
| Multinomial, linear 16 | 48,910 | 5.11% | 35297620 |
| Multinomial, linear 32 | 37,933 | 6.59% | 35297621 |
| Persistent 8, linear | 100,000 | 2.50% | 35297623 |

## Interpretation

The two 32-time Sudoku runs share the M distribution, update count, initialization seed and loss. Their 3.45-point difference at 180 NFE motivates further tests of the time grid.

Persistent lifetime 8 scores better than lifetime 32 at 180 NFE. Longer lifetimes reduce fresh-example exposure and retain states across more parameter updates. The experiments combine those effects.

CE directly supervises the clean answer from a model-generated state. A NELBO interpretation of these trajectories would require a new probabilistic derivation. The new rollout and persistent results reported here use CE.

These are exploratory, single-training-seed results. Validation outcomes informed the choice of follow-ups. Replication across seeds and held-out evaluation are needed for broader generalization claims. Training loss alone cannot rank solving performance.

## Run provenance

| Training | Slurm job |
| --- | --- |
| Released control | released seed 1 |
| Initial multinomial, log 16 | 35140216 |
| Multinomial, linear 32 | 35153951 |
| Multinomial, log 32 | 35153952 |
| Uniform M, log 16 | 35153953 |
| Linear tail 10/50, log 16 | 35153954 |
| Linear tail 20/30, log 16 | 35153955 |
| Persistent 8, linear | 35154444 |
| Persistent 16, linear | 35154446 |
| Persistent 32, linear | 35154448 |
| Initial Maze multinomial | 35140890 |

The released checkpoints are Sudoku aerdna/LAW-cs433/seed1/81-15385.ckpt and Maze aerdna/LAW-cs433/maze/rho2-seed1/19999-80000.ckpt.

Evaluation arrays 35190435 and 35193097 produced the 38 conditions. On sciCORE the per-problem files are under runs/law-evaluation-suite/35190435/<model>/<schedule>-<NFE>/results.json for Sudoku and runs/law-evaluation-suite/35193097/<model>/<schedule>-<NFE>/results.json for Maze. The W&B table at the top contains their aggregate scores.

Sudoku comparisons use the common Titan FP32 protocol. Earlier exploratory L40S results used different batch sizes and precision and can differ slightly. Inference-only schedule sweeps at 256 NFE have their own baseline values and are documented in the companion report.

[Schedule ablations and statistical tests](SCHEDULE_ABLATIONS_RESULTS.md) · [LAW paper](https://arxiv.org/abs/2610.30068)
