# Clock alignment in Maze-Hard and Sudoku-Hard

The dashboard plots progress as $s/N$. The model reads $t \simeq 1-(s-1)/N$, so this analysis uses the saved clock values directly. Maze uses the first 16 validation mazes and Sudoku the first 32 validation puzzles. All runs use the released seed-1 checkpoint, sampling seed 1, $T=1$, and the RTX 2060. The landmarks are maze #0 and Sudoku #28, which account for conspicuous late changes in the original recordings.

## Matched-clock interventions

All three interventions use exactly the 64 clock values of the native 64-pass run. `repeat4` calls the network four times per clock. `early192` calls it 25 times per clock at the first eight values, through $t\simeq0.891$, then once per clock. `hold32` calls it 33 times at one clock, the 29th value for Maze and the 23rd for Sudoku, with one call at every other clock. This holds the trajectory fixed up to and including the first call at the chosen clock.

The table reports the clock at the first pass from which the argmax stays correct through the end. The number in parentheses in each cell is that pass.

| Schedule | Maze #0 | Sudoku #28 |
| --- | ---: | ---: |
| Native 64 | 0.51563 (32) | Wrong at the end |
| Native 128 | — | 0.60938 (51) |
| Native 256 | 0.56250 (113) | 0.66407 (87) |
| Native 512 | — | 0.71680 (146) |
| Native 2,048 | 0.57569 (870) | — |
| Four calls per clock | 0.56250 (116) | 0.65625 (89) |
| Extra calls at the first eight clocks | 0.51563 (224) | 0.43751 (229) |
| Extra calls at one clock | 0.56250 (32) | Wrong at the end |

At $t=0.56250$, maze #0 was wrong on the first call and stably correct on the fourth. Its full first 29 predictions match the 64-pass recording. Sudoku #28 stayed wrong throughout its hold at $t=0.65625$ and ended wrong, even though four calls per clock made it correct near that value. The earlier clock history contributes to this Sudoku repair.

## Plotting resolution

Reading the native 256-pass trajectory only at the 64-pass clock values preserves the timing difference. In Maze, its mean open-cell entropy falls from $1.59\times10^{-3}$ to $4.01\times10^{-4}$ between $t\simeq0.578$ and $0.547$. Over the same interval the true 64-pass curve stays near $1.6\times10^{-3}$. In Sudoku, the 64-pass curve continues to oscillate where the native 256-pass trajectory already solves #28. The trajectory with four calls per clock is close to the native 256-pass trajectory on both measures. [Figure](matched_clocks.pdf)

For TV and JS, recompute the distances from the stored vocabulary probabilities at successive **common** clock values. This controls for the shorter interval in the dashboard's adjacent-pass comparison. The median across common intervals in $0.25\leq t\leq 0.75$ is taken after averaging over open or blank slots.

| Task | 64-pass TV | 256-pass TV at common intervals | 64-pass JS (nats) | 256-pass JS at common intervals (nats) |
| --- | ---: | ---: | ---: | ---: |
| Maze | $6.84\times10^{-5}$ | $2.61\times10^{-5}$ | $4.84\times10^{-6}$ | $7.50\times10^{-7}$ |
| Sudoku | $1.18\times10^{-2}$ | $1.05\times10^{-3}$ | $4.53\times10^{-3}$ | $1.89\times10^{-4}$ |

In config sweep E1 at $T=1$, both 32 and 256 passes solved every trajectory of the eight Maze examples. In the 12 matched trajectories that settled after $1-t>0.1$ in either run, the 256-pass budget settled earlier by clock in every case. These are three mazes, each with two draws from each of two seeds. The analogous Sudoku cohort contains no late solves at $T=1$. Baiges's larger study selected zero global clock shift and the identity power warp in all six fixed-$T=1$ budget comparisons for these two tasks. A population alignment can work at equal clock while particular repairs shift. [Config sweep data layout](../config_sweep/README.md) · [Baiges's aligned trajectories](../../BAIGES/interpretability/data/clock/focused_alignment.csv)

## Training interpretation

Sudoku and Maze supervise raw corrupted tokens in 10% and 25% of training updates, respectively. The other updates supervise the model on the detached prediction of a single pass from those tokens. From sampling pass 3 onward, the input comes from a looped pass, a history these checkpoints were never trained on. In config sweep E2, fix the probe clock at $t'=0.6$ and the temperature at $T=1$. In units of $D_E$, the mean update for inputs corrupted at $t=0.6$ and for carries saved after 32 sampling passes is 0.558 and 0.060 on Sudoku blank cells, and 0.491 and 0.00092 on Maze open cells. Different input types elicit very different updates from the same checkpoint. The local hold shows that additional updates can move the repair clock with training held fixed. The effect of changing the mixture on this lag is open.

The paper varies the multi-pass probability and reports accuracy, without measuring the clock of individual repairs. Jacobo's rollout, persistent and mixed training runs alter the inputs that receive supervision, and their reported comparisons change additional factors or measure endpoint accuracy. A matched training comparison would vary the one-pass loss weight at fixed training recipe and measure both the size of the update at the same input and the shift of the same events across budgets. Comparing from a shared saved distribution $q$ as input $qE$ would separate carry refinement from changes to the first prediction. [LAW paper, §3.2 and supplementary ablations](https://arxiv.org/html/2610.30068v4) · [Config sweep E2](../config_sweep/SUMMARY.md) · [Jacobo's training experiments](../../MAZE_SUDOKU_EXPERIMENTS.md#5-fine-tuning-mixto-y-variantes-persistentes-posteriores)

## Reproduce

The recorder outputs are `raw_data/<task>/clock_alignment_20261214_{repeat4,early192,hold32}`. The JSON clock schedules retain the exact stored 64-pass grid and are in `.cache/clock_alignment_20261214/`. If regenerating these schedules, use `numpy.repeat` with counts 4, 25 for the first eight values and 1 thereafter, or 33 at the single specified value and 1 at all others. The recorder arguments are in each `meta.json`.

```bash
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$PWD/.cache/clock_alignment_20261214/matplotlib" \
  .venv/bin/python other_experiments/clock_alignment/analyze.py \
  --figure other_experiments/clock_alignment/matched_clocks.pdf
```
