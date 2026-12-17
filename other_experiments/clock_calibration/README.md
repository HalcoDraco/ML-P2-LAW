# Calibrating the Sudoku clock against the carried-input loss

The released seed-1 Sudoku model mixes 10% supervised passes on corrupted tokens with 90% supervised second passes on detached expected embeddings. This pilot estimates how that loss mixture changes one update and uses the estimate to design a clock schedule. All measurements use the RTX 2060 and the lab's cached hard-Sudoku dataset.

## Effect of the noisy-input loss

The 10% term helped the model move towards the solution early in both paired continuations. On matching rollout inputs, the extra gain was about 0.4% of the carried-input-only model's early gain. The whole prediction moved about as much, and the second pair's updates moved slightly less in embedding space when averaged over all probed rollout passes.

| Fixed input and pass window | 90/10 minus 100/0, fit seed 90210 | 90/10 minus 100/0, fit seed 90211 |
| --- | ---: | ---: |
| Rollout, early, all blanks | +0.0185 [0.0106, 0.0271] | +0.0158 [0.0075, 0.0241] |
| Rollout, early, currently wrong blanks | +0.1386 [0.0714, 0.2090] | +0.0889 [0.0192, 0.1590] |
| Rollout, later, all blanks | −0.0021 [−0.0072, 0.0020] | +0.0025 [−0.0007, 0.0061] |
| Training-shaped carry, early, all blanks | +0.0558 [0.0336, 0.0784] | +0.0671 [0.0450, 0.0893] |
| Training-shaped carry, later, all blanks | +0.0095 [0.0061, 0.0130] | +0.0104 [0.0059, 0.0150] |

Entries are percentage points of correct-digit probability gained per pass with 95% paired bootstrap intervals. Early probes use passes 2, 3, 4, 5, 6 and 8. Later probes use passes 12, 16, 24, 32, 40, 48, 56 and 64. On rollout inputs, mean total variation across all probes changed by $-2.93\times10^{-8}$ and $-3.45\times10^{-5}$ in the two fits. In the replication, mean embedding distance travelled fell by $3.64\times10^{-5}D_E$ (95% interval [$-6.50$, $-0.93$] × $10^{-5}D_E$) across all rollout probes, while the early reduction in distance to the true embedding increased by $1.58\times10^{-4}D_E$ (95% interval [$0.70$, $2.46$] × $10^{-4}D_E$).

In free rollouts from the shared released first pass, the median stable-solve lead was zero. Among common solves, the first 90/10 continuation settled earlier for 15 puzzles, later for 5 and at the same pass for 471. The mean lead was $+0.00111$ in $t$ (95% interval [$0.00029$, $0.00216$]). In the repeat, the counts were 10, 10 and 470, with mean lead $+0.00003$ (95% interval [$-0.00035$, $0.00041$]). Some individual repairs moved several passes. Final sampled solves were 494 versus 491 in the first pair and 492 versus 491 in the second, listing the 90/10 arm first. The released model's replay reproduced the original linear recording's exact-match flags and sampled final outcomes.

## Sampling result

The calibrated clock is lower on 59 of 64 passes. It reaches $t\leq 0.5$ at pass 22, compared with pass 34 for the linear clock, and uses $t\simeq 0.0156$ from pass 44 through 64. On the fixed calibration inputs, the RMSE to the probability target fell from $1.09\times10^{-4}$ to $6.68\times10^{-5}$.

| Schedule | Final sampled exact match | Final argmax exact match |
| --- | ---: | ---: |
| Linear | 494/512 (96.48%) | 494/512 (96.48%) |
| Calibrated | 493/512 (96.29%) | 493/512 (96.29%) |

The two schedules solved the same 493 puzzles in common. Validation puzzle 262 was continuously correct from pass 9 under the linear clock and stayed wrong throughout the calibrated run. Among the common solves, stable correctness arrived earlier on 7 puzzles, later on 6 and at the same pass on 480. The final sample difference was −0.20 percentage points, with a paired bootstrap interval of [−0.59, 0.00] percentage points. All initial token states and all first-pass distributions match exactly. [Dashboard](../threshold_stopping_dashboard/index.html)

The mean realized total-variation update over blank cells was 0.05156 linear and 0.05163 calibrated over passes 2–8, then 0.00338 and 0.00327 over passes 9–64. The mean realized gain in true-digit probability per blank per pass was 3.742 and 3.733 percentage points early, then 0.0031 and 0.0029 percentage points late.

The clock correction fit the calibration puzzles and generalized poorly to fixed rollout inputs from the held-out puzzles. Across the 11 probed passes with a reduced clock, the same-input RMSE to the held-out target rose from $2.05\times10^{-4}$ to $2.80\times10^{-4}$ using the first pair's estimate, and from $1.87\times10^{-4}$ to $2.65\times10^{-4}$ using the second pair's estimate. Lowering the clock raised mean outgoing true-digit probability by 0.0030 percentage points (95% interval [−0.0009, 0.0076]) and raised mean total variation by $6.73\times10^{-5}$ (95% interval [$3.57$, $9.84$] × $10^{-5}$) on those unchanged inputs. Mean embedding distance travelled also rose by $6.70\times10^{-5}D_E$ (95% interval [$3.39$, $9.95$] × $10^{-5}D_E$).

## Design

**Paired continuations.** Start both arms from the released EMA weights. The 90/10 arm uses $0.9 L_{\mathrm{carry}}+0.1 L_{\mathrm{raw}}$ per batch. The 100/0 arm uses $L_{\mathrm{carry}}$. The weighted loss is the expected loss under branch sampling. Both arms use 256 AdamW updates at learning rate $3\times10^{-5}$, batches of 16 distinct training puzzles, the same carried-input times and dropout draws, and identical token embeddings. The released proposer stays fixed and produces both arms' detached carried inputs with the lab's corruption, time offset and carry-temperature distribution. Both continuations update the backbone and vocabulary head. The second training seed repeats this comparison with a new draw of training puzzles, noise and dropout. This construction estimates the effect of the loss intervention near the released solution. The influence of the original 15,385 updates, including feedback through a changing proposer and embedding matrix, remains open. [Checkpoint recipe](https://huggingface.co/aerdna/LAW-cs433/blob/main/seed1/config.yaml) · [Lab loss](../../external/law/algo.py) · [LAW paper §3.2 and Appendix A.5](https://arxiv.org/html/2610.30068v4)

**Signed progress.** For each blank cell $\ell$ with solution digit $y^\ell$, the gain is $\hat p(y^\ell)-q(y^\ell)$, where the fixed input is $c=qE$. The average over blank cells measures progress in correct-digit probability per pass. The arms share both $q$ and $t$, so their progress difference is just the difference in outgoing probability assigned to the true digit. Total variation measures how much the whole prediction changes. The replication also measures $\|\hat pE-qE\|/D_E$ and the decrease in distance to $E(y^\ell)$ in those units. For the diagnosis, validation puzzles 128–639 supply independent training-shaped inputs generated by one forward from appropriately corrupted answers and ordinary rollout inputs generated by the released model. Each refitted arm also rolls out after the same released first pass. The stable-pass clock is measured among puzzles solved by both arms. Intervals resample whole puzzles and are conditional on the fitted pair.

**Clock schedule.** Only puzzles 0–127 are used to select the schedule. At each pass $s$ of the 64-pass linear run, measure the release's outgoing true-digit probability $P_{\mathrm{release},s}(t_s)$ and the paired difference $D_s=P_{90/10,s}(t_s)-P_{100/0,s}(t_s)$ on the same fixed input. Target $P_{\mathrm{release},s}(t_s)-\max(D_s,0)$. Subtracting the same incoming probability on both sides would express the same target as a change. Probe the release at candidate $t'\leq t_s$ on that same input, then jointly minimize squared error over the 64 passes subject to a nonincreasing clock. The first pass stays at $t=1$ and the last at the native final clock. This fits one shared schedule, requires no additional calls or solution labels during sampling, and leaves the temperature at $T=1$. Test it against the linear schedule on puzzles 128–639, with paired initialization and categorical decode noise. [Clock values](schedule.json) · [Calibration per pass](calibration.csv)

## Reproduce

The paired checkpoints and diagnostics are written to `.cache/clock_calibration_20261214/`. The release sampling runs use `raw_data/sudoku-hard/clock_calibration_20261214_{linear,matched}`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
study=other_experiments/clock_calibration
.venv/bin/python "$study/study.py"
.venv/bin/python "$study/probe.py" calibrate
.venv/bin/python "$study/probe.py" measure
.venv/bin/python "$study/study.py" --name fit2 --fit-seed 90211
.venv/bin/python "$study/probe.py" measure --fit-name fit2 --name replication
.venv/bin/python scripts/record_trajectories.py sudoku-hard --problems 128-639 \
  --steps 64 --temperature 1 --batch-size 32 --metrics batched --seed 1 \
  --tag clock_calibration_20261214_linear
.venv/bin/python scripts/record_trajectories.py sudoku-hard --problems 128-639 \
  --steps 64 --temperature 1 --batch-size 32 --metrics batched --seed 1 \
  --time "@$study/schedule.json" --tag clock_calibration_20261214_matched
.venv/bin/python scripts/build_dashboard.py --offline
.venv/bin/python "$study/results.py"
```
