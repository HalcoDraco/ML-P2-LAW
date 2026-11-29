# Config sweep: does LAW's sampling follow its training noise?

Pablo's request of 2026-11-29. **Status: planned, nothing run yet.** This file is the plan to follow. It has two parts:
- **Part A (§1–§10)** is the sweep Pablo asked for.
- **Part B (§11–§14)** holds the two additions he approved the same day: the two seeds against each other, and the training input of the looped pass. They are kept apart: they have their own data, figures, procedure and report section, and nothing in Part A depends on them.

Once the sweep has run, the results go into the research notebook and the plan (`experiments_pablo/RESEARCH_PLAN.md`, O15), and this folder gets a `README.md` like the other studies. Notation: [NOTATION.md](../../NOTATION.md). Paths are relative to the repo root.

## Index

**Part A: the sweep Pablo asked for**

1. [Question](#1-question)
2. [What is compared](#2-what-is-compared)
3. [The 88 runs](#3-the-88-runs)
4. [Wall-clock estimate](#4-wall-clock-estimate)
5. [Derived data, kept for later plots](#5-derived-data-kept-for-later-plots)
6. [Aggregation and error bands](#6-aggregation-and-error-bands)
7. [Figures, and how to show 250 of them](#7-figures-and-how-to-show-250-of-them)
8. [What the existing recordings already show](#8-what-the-existing-recordings-already-show)
9. [Choices to confirm with Pablo](#9-choices-to-confirm-with-pablo)
10. [Procedure](#10-procedure)

**Part B: additions, approved on 2026-11-29**

11. [B1: the two seeds against each other](#11-b1-the-two-seeds-against-each-other)
12. [B2: the training input of the looped pass](#12-b2-the-training-input-of-the-looped-pass)
13. [Estimate and procedure for Part B](#13-estimate-and-procedure-for-part-b)
14. [Other options, not confirmed](#14-other-options-not-confirmed)

15. [Files](#15-files)

# Part A: the sweep Pablo asked for

## 1. Question

In training, the first pass at time $t$ sees the answer $x$ corrupted by the uniform forward process. In sampling, the pass at time $t$ sees the state $c$ built from the previous pass. **Does the sampling trajectory follow the training noise?** In other words, at each $t$, are as many slots right in the sampler's state as in the corrupted answer $z_t$? There are two figures per run (§7):

1. **% of generated slots correct against $t$**, for the sampler's decode and for the training noise. Panel 1.1 decodes with the argmax ($\eta_{\max}$); panel 1.2 samples ($\eta_{\mathrm{raw}}$).
2. **Hamming distance against $t$** between the two correct/incorrect masks, with the same two panels.

Each figure is made for every run and, aggregated, at four levels (§6). The data are kept for later plots (§5).

## 2. What is compared

**Training noise.** It is the lab's `UniformState.q_xt` (`github/law/trainer_base.py`), called by `LAW_BASE.nll` (`github/law/algo.py`), with the log-linear schedule of all three checkpoints (`noise.type=log-linear`, $\varepsilon = 10^{-3}$, not adaptive). It applies to every generated slot $\ell \ge P$; the prompt stays clean:

$$z_t^\ell = \begin{cases} x^\ell & \text{with probability } \alpha_t,\\ v^\ell \sim \mathrm{Uniform}(V) & \text{otherwise,}\end{cases} \qquad \alpha_t = \varepsilon + (1-\varepsilon)(1-t).$$

The replacement is drawn from the whole vocabulary ($\lvert V\rvert = 12$, $6$, $49153$), so it equals $x^\ell$ by chance with probability $1/\lvert V\rvert$. The expected share of correct slots is therefore

$$b(t) = \alpha_t + \frac{1-\alpha_t}{\lvert V\rvert} = 1 - (1-\varepsilon)\Big(1 - \frac{1}{\lvert V\rvert}\Big)\,t .$$

**This is a straight line in $t$, the same for every problem, $T$, $N$ and seed.** From $t = 1$ to $t = 0$ it goes from 8.4% to 100% (Sudoku), 16.8% to 100% (Maze) and 0.1% to 100% (GSM8K). Simulating the noise only adds binomial scatter around it. Training noises every generated slot: Sudoku's clue cells and separators, Maze's walls, start and goal, and GSM8K's EOS and `[PAD]` tail (`data.train_on_pad=True`).

**Simulated noise.** There is one forward-noise trajectory per (task, seed, problem), with the marginal of `q_xt` at every $t$. Draw $u^\ell \sim U(0,1)$ and $v^\ell \sim \mathrm{Uniform}(V)$ once per slot. Then $z_t^\ell = v^\ell$ if $u^\ell < 1 - \alpha_t = (1-\varepsilon)\,t$, and $z_t^\ell = x^\ell$ otherwise. This is the lab's test `rand < 1 - alpha_t`, with the same `rand` at every $t$.
- The trajectory is monotone: a slot corrupted at $t$ is corrupted at every larger $t$.
- It does not depend on $N$ or $T$, so runs that differ only in those share it (common random numbers).
- The generator is `numpy.random.default_rng([20261129, task, seed, dataset index])`, so seeds 1 and 100 get different noise.

**Sampler side.** After $k$ passes the recording holds two decodes of every generated slot: the argmax $y^{\max}_k$ (`top1_id`) and the sampled decode $y^{\mathrm{raw}}_k$ (`sample_id`). Here $k = 0, \dots, N$, and $k = 0$ is the random tokens $z$, stored in `step0.npz` (AGENT_DOCUMENTATION.md §5.2). The correct/incorrect masks are

$$m^\ell_k = \mathbb 1\big[y^\ell_k = x^\ell\big] \ \text{(one per decoder)}, \qquad n^\ell_t = \mathbb 1\big[z^\ell_t = x^\ell\big].$$

**How $k$ and $t$ are aligned.** The decode after $k$ passes is read from $\hat p$ of pass $k$. Its expected embedding is the input of pass $k+1$, so it is compared with the training input at the time of that pass:

$$\tau_k = \texttt{linspace}(1,\,10^{-5},\,N+1)[k], \qquad k = 0, \dots, N .$$

The random tokens sit at $\tau_0 = 1$, which is pure noise in training. The final decode sits at $\tau_N = 10^{-5}$, which is clean. For $k < N$, $\tau_k$ is `metrics.npz` `t[k]`. With this alignment both curves describe the input of $f_\theta$ at $t$. The other alignment puts the decode of pass $k$ at that pass's own time, $\tau_{k-1}$. It compares a prediction of $x$ with a noisy input, and it moves the model's curve by $1/N$; it is a plotting option (`--align output`).

**The answer $x$.**
- **Sudoku:** the unique solution, 89 slots (`problems.jsonl` `solution_tokens`).
- **Maze:** the labelled solution (`solution_tokens`, 400 slots), which is what training noises. A correct grid with another shortest path counts the cells that differ as wrong (NOTATION.md §5, item 8).
- **GSM8K:** there is no token-level answer. The gold is a number, and the model writes a program, one EOS, then `[PAD]`. Use the run's own final argmax decode $y^{\max}_N$ as $x$. The figure then shows the share of slots that already hold their final token: convergence, not correctness. The argmax curve ends at 100% by construction. The noise of this $x$ has the same marginal $b(t)$, which never depends on $x$.

**Regions.**
- **all** (default): all generated slots, exactly what training noises.
- **content**, computed too: the slots of NOTATION.md §5, "Which slots". These are Sudoku's blank cells (51 per hard puzzle), Maze's open cells (about 250) and GSM8K's slots before the first EOS of $x$ (153 of 444 on average in the existing `gsm8k-scratch` recording).

**Per problem $i$ and region $R_i$**, the curves are:
- the model's share correct $a_i(k) = \frac{1}{\lvert R_i\rvert}\sum_{\ell \in R_i} m^\ell_k$ (one per decoder);
- the noise's share correct $\tilde b_i(k) = \frac{1}{\lvert R_i\rvert}\sum_{\ell \in R_i} n^\ell_{\tau_k}$;
- the normalized Hamming distance

$$h_i(k) = \frac{1}{\lvert R_i\rvert}\sum_{\ell \in R_i} \big\lvert m^\ell_k - n^\ell_{\tau_k}\big\rvert \in [0, 1].$$

$h$ is normalized so that tasks with 89, 400 and about 444 slots can be averaged; the count is $\lvert R_i\rvert\,h_i(k)$. Problems weigh equally in every mean.

## 3. The 88 runs

| Task | Model | $N$ | $T$ | Seeds | Runs | Batch size |
|---|---|---|---|---|---|---|
| Sudoku | `sudoku-hard` | 64, 128, 256, 512 | 0.1, 0.5, 1, 2 | 1, 100 | 32 | 64 (one batch of 8) |
| Maze | `maze-hard` | 32, 64, 128, 256 | 0.1, 0.5, 1, 2 | 1, 100 | 32 | 16 (one batch of 8) |
| GSM8K | `gsm8k-scratch` | 32, 64, 128 | 0.1, 0.5, 1, 2 | 1, 100 | 24 | 4 (two batches) |

- **Problems.** Each run uses 8 problems, the first 8 of the evaluation set (GSM8K test 0–7, Sudoku and Maze validation 0–7). They are the same in every run, so runs pair by problem.
- **Seed.** It is `config.seed`, which sets the random tokens $z$ and the decode noise but never the problems.
- **Sampler.** The lab's sampler, unmodified: the recorder's defaults `--state-update law --init tokens --time lab`.
- **Batch sizes.** The recorder's defaults. GSM8K peaks at 3.3 GiB at batch 4; batch 8 is untested with the recorder on this 6 GB card.

One run:

```bash
.venv/bin/python scripts/record_trajectories.py sudoku-hard --num-examples 8 --steps 64 --temperature 0.1 --seed 1 \
  --out-dir experiments_pablo/config_sweep/data/recordings/sudoku-hard/steps64_T0.1_n8_bs64_seed1
```

**The queue**, `run_recordings.py`, is still to be written, on the model of `experiments_pablo/long_refinement/run_recordings.py`. It should:
- list the 88 runs with their status (done means the folder holds `meta.json`);
- record what is missing, in this order: Sudoku, Maze, GSM8K (cheapest first), and within a task by seed, $T$, $N$;
- move an incomplete folder aside (suffix `.failed-<date>`);
- refuse to start if `nvidia-smi` shows another process;
- log to `data/queue.log` and print each run's estimate (§4);
- stop after the current run when `STOP` exists in this folder.

**Where the recordings go.** They go to `data/recordings/<model>/<tag>/`, which is git-ignored and outside `raw_data/`, as for `settle_detection/`. This keeps 88 more runs out of the dashboard's menu (it has 37). To see one in the dashboard, copy its folder to `raw_data/<model>/` and rebuild (`scripts/build_dashboard.py`). To share them: `scripts/recordings.py --raw-dir experiments_pablo/config_sweep/data/recordings export --all`.

**Temperatures against training.** Training drew the carry temperature from $[1/\rho, \rho]$, half of the draws below 1 and half above (`LAW_BASE._carry_temperatures`). That range is $[0.5, 2]$ for Sudoku and Maze ($\rho = 2$) and $[1/3, 3]$ for GSM8K ($\rho = 3$). So $T = 0.1$ is outside it for all three models, and $T = 0.5$ and $T = 2$ are at its edges for Sudoku and Maze.

**New settings.** $T = 0.5$ and $T = 2$ have never been recorded. Sudoku and Maze have never been recorded at $T = 0.1$; the closest is one 16-pass Maze run at $T = 10^{-4}$.

## 4. Wall-clock estimate

The estimate comes from the `meta.json` timings of the existing recordings on this machine (RTX 2060), and assumes that nothing else uses the GPU. Some earlier recordings (`*_heldoutA0_*`, `sweep_n_equals_l_*`) took 5–8 times longer than these figures, probably because the GPU was shared.

| Task | Runs | Passes per $(T, \text{seed})$ | One pass, 8 problems | Per run on top | Total |
|---|---|---|---|---|---|
| Sudoku | 32 | 960 | 0.037–0.073 s: 4.5 ms per puzzle with 16 and 32 puzzles; the upper value assumes 8 puzzles are no faster than 16 | about 10 s: start-up, checkpoint, scoring | 10–15 min |
| Maze | 32 | 480 | 0.10–0.20 s: 12.5 ms per maze with 16 mazes; same upper bound | about 10 s | 12–19 min |
| GSM8K | 24 | 224 | 1.29 s: 2 batches × 0.645 s, the same on 6 recordings at batch 4. Two thirds of it is the recorder's float64 metrics over the 49k vocabulary | 14 s, plus scoring at 17 ms per distinct program (one sandbox process each, 8 workers). At $T \ge 1$ nearly every decode differs: up to 3,584 programs per $(T, \text{seed})$ | 48–51 min |
| **All** | **88** | | | | **1.2–1.4 h** |

Then the analysis takes about 10 min on the CPU: the noise, the bootstrap and about 260 figures. Disk: about 0.8 GB (Sudoku 260 MB, Maze 410 MB, GSM8K 150 MB, more at high $T$). A recorder mode that stores only tokens would cut GSM8K by about two thirds. It is not worth it: the full metrics are what make the 88 recordings reusable for the stopping study, for example to test whether thresholds transfer across $N$ and $T$ (plan §7, step 3).

## 5. Derived data, kept for later plots

`analyze.py` writes `data/derived/<model>/<tag>.npz` for each run. It holds:
- the times $\tau_k$, and $\lvert R_i\rvert$ for each problem and region;
- the masks $m_k$ (both decoders) and $n_{\tau_k}$, as `np.packbits` of shape (P, N+1, J);
- the curves $a_i(k)$, $\tilde b_i(k)$, $h_i(k)$ and $e_i(k)$ (§7) for each region and decoder;
- the slot type of every slot: Sudoku clue, blank or separator; Maze wall, open, start, goal or labelled path; GSM8K program, EOS or `[PAD]`;
- the analytic $b(\tau_k)$ and the run's settings.

That is a few hundred kB per run. Together with the recordings, which keep every metric of NOTATION.md §5 and, for Sudoku and Maze, the whole $\hat p$, any later plot is a read, with no GPU. `data/aggregates.npz` holds every aggregate curve and band of §6, on the common grid.

## 6. Aggregation and error bands

**Levels**, in Pablo's order. Each aggregate is a macro-average, the unweighted mean of its children's curves:

| Level | Averaged over | Plots | Children per plot |
|---|---|---|---|
| 0 | (one run) | 88 | its 8 problems |
| 1 | $N$ | 24 (task × $T$ × seed) | 4 runs (GSM8K 3) |
| 2 | $T$ | 6 (task × seed) | 4 |
| 3 | task | 2 (seed) | 3 |
| 4 | seed | 1 | 2 |

So at level 3 the GSM8K curve weighs as much as the Sudoku one, although it averages 12 runs and Sudoku's averages 16.

**A common $t$ grid.** Runs with different $N$ have different grids, but the grids nest. The $\tau$ of an $N$-step run are every $(512/N)$-th point of $\texttt{linspace}(1, 10^{-5}, 513)$; map them by index, not by float. That 513-point grid serves every level. Between its own points a run's curve holds its last value, because the state after $k$ passes is what the sampler keeps until pass $k+1$ updates it. Do not interpolate linearly: that would invent states between passes. Each problem's curve is put on the grid first, and then averaged.

**Bands.**
- **Level 0:** the 95% bootstrap percentile interval of the mean over the 8 problems (2,000 resamples).
- **Levels 1–4:** the same interval for the macro-average, from a cluster bootstrap. Each resample draws a task's 8 problems once and uses that draw in every run of the task (every $T$, $N$ and seed), because the same 8 problems appear in all of them. Tasks are resampled independently. The band therefore carries the problem-level uncertainty through every average and respects the pairing.
- **What the band leaves out:** the spread across the children. $N$, $T$ and the task are design choices, not random samples, and there are only 2 seeds. That spread is drawn instead as thin lines, one per child, under the bold macro-average. The option `--band spread` draws ±1 SD across the children instead.
- **Memory:** run the bootstrap one quantity at a time, in float32 (88 runs × 2,000 × 513 values is 360 MB per quantity).

## 7. Figures, and how to show 250 of them

**The two figures Pablo asked for**, each with an argmax panel and a sampled panel:
- **Figure 1:** % correct against $t$. It shows the sampler (mean and band), the simulated noise (mean and band), and the analytic $b(t)$ as a dashed line.
- **Figure 2:** $h$ against $t$ (mean and band). A dashed line shows the value the two shares alone predict, $e_i(k) = a_i(k)\,(1 - b(\tau_k)) + (1 - a_i(k))\,b(\tau_k)$; §8 says why it matters.
- **Axes:** $t$ runs from 1 to 0, left to right, in sampling order as in the dashboard; $y$ runs from 0 to 100%.
- **Count:** 88 runs × 2 + 33 aggregates × 2 = 242 figures.

They are not meant to be read one by one. **Two small-multiple layouts carry the sweep.** Both share their axes, and every panel shows argmax, sampled and noise with one color each, the same in every figure.

- **A grid with margins, one per task × seed** (6 per metric):
  - Rows are $T$ and columns are $N$, so a task's 12–16 runs sit side by side.
  - An extra column, "all N", holds the four level-1 aggregates.
  - An extra row, "all T", holds the average over $T$ at each $N$ (cheap, and not requested), and its corner holds the level-2 aggregate.
  - It works like a pivot table with totals.
- **The overview** (1 per metric):
  - Rows are seed 1, seed 100 and both seeds; columns are Sudoku, Maze, GSM8K and all tasks.
  - The seed × task cells are level 2, the "all tasks" column is level 3, and the corner is level 4.
  - The bottom row's task cells (both seeds, per task) are an extra.

**So the whole hierarchy fits in 7 figures per metric, 14 in all.** `plots.py` also writes `figures/index.html`, a static page. It shows the overviews first, then the grids task by task, then a table that links every two-panel figure (rows: task × seed × $T$; columns: $N$ and "all N").

File names follow the hierarchy:
- `figures/runs/<task>/seed<s>/T<T>_N<N>_{correct,hamming}.png`
- `figures/agg_N/<task>/seed<s>_T<T>_...`, `figures/agg_T/<task>_seed<s>_...`, `figures/agg_task/seed<s>_...`, `figures/agg_seed/all_...`
- `figures/grids/<task>_seed<s>_{correct,hamming}.png` and `figures/overview_{correct,hamming}.png`

Options: `--region content`, `--align output`, `--band spread`, and `--x` (§14).

The report is `config_sweep.ipynb`, findings first, with the overviews and the grids, like the other studies. Part B gets its own section after Part A's.

## 8. What the existing recordings already show

The existing recordings answer figure 1 in part. Below, the decoded tokens (argmax, all generated slots, mean over problems) are compared with the training noise at the same $\tau_k$, after $k$ passes. Read-only computation on 2026-11-29:

| Recording | Model / noise, %: $k = 0$ | 1 | 2 | 5 | $N/2$ | $N$ |
|---|---|---|---|---|---|---|
| `sudoku-hard` 32 × 64, $T = 1$ | 8.2 / 8.4 | 86.0 / 9.9 | 94.5 / 11.3 | 97.9 / 15.6 | 97.9 / 54.2 | 97.7 / 100 |
| `maze-hard` 16 × 64, $T = 1$ | 16.0 / 16.8 | 98.7 / 18.1 | 98.7 / 19.4 | 98.8 / 23.3 | 99.5 / 58.4 | 99.5 / 100 |
| `gsm8k-scratch` 16 × 128, $T = 0.1$ (share equal to the final argmax) | 0.0 / 0.1 | 86.3 / 0.9 | 87.9 / 1.7 | 92.2 / 4.0 | 99.9 / 50.1 | 100 / 100 |

After one pass, the content slots are 75.6% right (Sudoku blank cells), 98.0% (Maze open cells) and 62.4% (GSM8K program). The sampled decode is within 6 points of the argmax in all three.

- **The sampler is far ahead of the training noise from the first pass on.** This is by design: the state is the expected embedding of a prediction of $x$, and nothing noises it again. Both curves are at chance at $k = 0$ and near 100% at $\tau_N$. In between, the model's curve is a plateau near its final value and the noise is a diagonal. What the sweep can add is how this depends on $T$ (0.5 and 2 never recorded) and on the decoder, for example whether a high $T$ makes the trajectory gradual.
- **On a linear $t$ axis the model's rise is invisible.** It happens within the first passes, at $t \ge 1 - 5/N$, which is 1% of the axis at $N = 512$. Averaging over $N$ therefore averages curves that differ only there. `--x log1mt` (§14) spreads those passes out.
- **Figure 2 is determined by figure 1.** The noise is drawn independently of the sampler, so the expected distance, given the model's mask, is $e_i(k)$ above: only the two shares enter it, and the measured $h$ scatters around the dashed line. Figure 2 cannot show whether the model's errors fall where the noise's would. B1 (§11) tests that.
- **Only the first pass of training sees $z_t$.** Every sampling pass after the first is a looped pass, trained on another input; B2 (§12) measures it.

## 9. Choices to confirm with Pablo

| Choice | Made here | Alternative |
|---|---|---|
| Alignment of pass and time | the decode after $k$ passes at $\tau_k$, the time of the pass it feeds (§2) | the decode of pass $k$ at its own time (`--align output`) |
| GSM8K's $x$ | the run's final argmax: convergence, not correctness | one $x$ per problem for all runs, such as Part B's $\tilde x$ (§12) |
| Default region | all generated slots, what training noises | content slots (computed too) |
| Noise draws | one monotone trajectory per (task, seed, problem), shared across $N$ and $T$ | a fresh draw at every $t$ (same marginals) |
| Bands of the aggregates | the 95% CI of the macro-average (cluster bootstrap over problems), with thin child lines | ±1 SD across the children (`--band spread`) |
| Recordings | `data/recordings/`, outside the dashboard | `raw_data/`, so the dashboard shows all 88 |

## 10. Procedure

0. **Checks.**
   - `nvidia-smi` shows no other process.
   - The three checkpoints are downloaded (`.venv/bin/python scripts/registry.py`), and the Sudoku and Maze datasets are in `data_cache/`.
   - Neither `scripts/record_trajectories.py` nor a lab repo has changed since the last faithfulness checks (2026-11-29 for `gsm8k-scratch`; 2026-11-16 and 2026-11-17 for Sudoku and Maze). If one has, rerun the check (AGENT_DOCUMENTATION.md §4.6).
1. **Queue and pilot.** Write `run_recordings.py`, then record a pilot: for each task, the smallest $N$ at $T = 1$ with seed 1 (about 1.5 min).
2. **Analysis, checked on the pilot.** Write `analyze.py` and check, on the pilot:
   - step 0 is at chance, $1/\lvert V\rvert$, under both decoders;
   - the simulated noise's mean over slots and problems is within binomial error of $b(\tau_k)$ at every $k$, and $h$ is within error of $e$;
   - all slots right agrees with the recorder at every step: `correct_*` for Sudoku (all 89 slots), `exact_*` for Maze (the label, not the valid-path criterion). The cell counts agree with `wrong_cells_*`. For GSM8K, the argmax share is 100% at $k = N$;
   - two runs that differ only in $T$ get the same $u$ and $v$.
3. **The queue.** Start it in the background: `run_recordings.py --run`, about 1.2–1.4 h. Write a notebook entry when it starts.
4. **First figures.** Write `plots.py`, starting with the pilot's per-run figures, and show them to Pablo before the rest.
5. **The full analysis.** After the queue, run `analyze.py` on all 88 and then `plots.py` (about 10 min). Look at the overview first.
6. **Report and bookkeeping.**
   - Write Part A's section of the report and a notebook entry with the results.
   - Update the research plan: O15, a hypothesis for the result, the status and the next steps.
   - Write `README.md` for this folder.
   - Update the study lists in `experiments_pablo/AGENTS.md`, `experiments_pablo/README.md` and the root `AGENTS.md`.

# Part B: additions, approved on 2026-11-29

Both additions read Part A's recordings and derived data and add nothing to Part A's figures. Their outputs go to `data/additions/` and `figures/additions/`.

## 11. B1: the two seeds against each other

**Why.** Figure 2 compares the sampler's mask with an independent noise draw, so it only restates the two shares (§8). Uniform noise also has a signature in *where* it errs: it corrupts each slot independently of the others and of the problem, so two draws hit unrelated slots and differ at a share $2b(1-b)$ of them. The model's errors need not behave that way. If some slots are hard (a cell with few constraints, a fork in the maze, one line of a program), both seeds will err there. The sweep's two seeds give two independent trajectories of the same problems, so they can test this without new runs.

**What is computed.** For each (task, $T$, $N$), pair the runs of seed 1 and seed 100: same 8 problems, same $x$. For each problem $i$, pass count $k$, decoder and region, compute the distance between the two seeds' correct/incorrect masks,

$$h^{\mathrm{s}}_i(k) = \frac{1}{\lvert R_i\rvert}\sum_{\ell\in R_i}\big\lvert m^{(1)\ell}_k - m^{(100)\ell}_k\big\rvert,$$

and its value if each seed's errors fell on slots chosen independently of the slot, with the observed shares:

$$e^{\mathrm{s}}_i(k) = a^{(1)}_i(k)\,\big(1 - a^{(100)}_i(k)\big) + a^{(100)}_i(k)\,\big(1 - a^{(1)}_i(k)\big).$$

The summary is the **positional agreement**, pooled over problems:

$$A(k) = 1 - \frac{\sum_i h^{\mathrm{s}}_i(k)}{\sum_i e^{\mathrm{s}}_i(k)}.$$

- $A = 0$ when the errors fall where independent noise would put them; $A = 1$ when both seeds err on exactly the same slots (with equal counts); $A < 0$ when they avoid each other.
- $A$ is undefined when neither seed has an error. At the plateau most problems are solved under both seeds and drop out, so there $A(k)$ asks whether the two seeds get the same cells of the unsolved problems wrong.
- **Check:** the two seeds' simulated noises (§2) must give $A \approx 0$.
- **GSM8K** needs one $x$ for both seeds: the pseudo-answer $\tilde x$ of B2 (§12). At $T = 0.1$, $N = 128$, seed 1's final mask is then all ones by construction.

**Figures** (`figures/additions/seeds/`):
- Per (task, $T$, $N$), 44 in all: two panels (argmax, sampled), each with $h^{\mathrm{s}}$ (mean and band), $e^{\mathrm{s}}$ dashed, and the two noise draws' distance in gray.
- Aggregates use the levels of §6 without the seed level, which the comparison uses up: over $N$ (12, task × $T$), over $T$ (3) and over tasks (1). The bands and the layouts are those of §6–§7: one grid per task (rows $T$, columns $N$, with margins) and an overview row.
- A table of $A(k)$ at $k = 1, 2, 5, N/2, N$ for every (task, $T$, $N$).

**Cost:** no GPU, and under a minute on the CPU, from Part A's derived data (§5).

## 12. B2: the training input of the looped pass

**Why.** Training shows the network two kinds of input (`LAW_BASE.nll`, `github/law/algo.py`). One update goes like this:
1. Draw $t$ and corrupt $x$ into $z_t$ (§2).
2. Run a first pass, $f_\theta(E(z_t), t)$.
3. With probability 0.9 (Sudoku, GSM8K) or 0.75 (Maze), run a second pass at $t - \delta$, on the expected embedding of the first pass's prediction:

   $$c = \mathrm{sg}\big[\mathrm{softmax}\big(g(h)/T_c\big)\,E\big], \qquad h = f_\theta(E(z_t), t),$$

   with the prompt slots reset to their clean embeddings. $T_c$ is drawn from $[1/\rho, \rho]$, and $\delta$ = `algo.dt` = $1/L$: 1/180, 1/800 and 1/512. This is exactly one step of a sampler with $N = L$, the lab's default number of steps. $c$ gets no other perturbation (`carry_regularization.gaussian_std` and `rotation_fraction` are 0).
4. The loss is applied to the last pass only (`last_only`), so in most updates the network is trained on what it does with $c$.

**Sampling uses these two kinds of input in order.** The first pass gets $E(z)$ at $t = 1$, which is the first kind: training's $z_1$ is pure noise, $\alpha_1 = 10^{-3}$. Every later pass gets $c_k = \hat p_k E$ at $\tau_k$, which is the second kind. So for passes $2, \dots, N$, Part A's corrupted answer $z_{\tau_k}$ is not the input the network was trained on at that time. The training input at $\tau$ is

$$c^{\mathrm{train}}_\tau = \mathrm{softmax}\Big(g\big(f_\theta(E(z_{\tau+\delta}),\ \tau + \delta)\big)/T_c\Big)\,E, \qquad z_{\tau+\delta} \sim q_{\tau+\delta}(\cdot \mid x):$$

the model's one-pass prediction from the answer corrupted at $\tau + \delta$. B2 measures it and compares it with the sampler's state at the same $\tau$, both decoded the same way.

**What it can show.**
- **Near $t = 1$ both are one pass from (almost) pure noise**, so they should agree, which is a check. At $N = L$ the sampler's second pass is in distribution, except for the share $\varepsilon$ of the answer that training's $z_1$ keeps.
- **As $\tau$ falls, the two improve for different reasons.** The training input improves because $z_{\tau+\delta}$ hands it a share $\alpha_{\tau+\delta}$ of the answer for free. The sampler's state improves through $k$ passes of refinement, and nothing is handed to it.
  - Early in the run the sampler is likely cleaner. In §8, Sudoku is 98% right after 5 passes, while training at that $\tau$ starts from an answer with 92% of its slots corrupted. Then the network sees, at $\tau$, inputs cleaner than anything training showed it at that time: the time conditioning reports more noise than there is.
  - Late in the run, on the problems that stay wrong, the sampler is likely dirtier. At small $\tau$ training only showed nearly clean inputs, so the looped pass receives errors it was never trained to fix. That would explain why late passes almost never change correctness (H14).
- **An effective time.** Inverting the training-input curve (mean over problems) gives, for each sampler state, the time $\tau'$ at which training produced inputs that are equally correct. $\tau' \approx \tau$ means the sampler keeps time with training, and $\tau' < \tau$ means it runs ahead of its clock. This is one curve $\tau'(\tau)$ per configuration, and it aggregates like the others.

**What is recorded.** For each task, seed and $T$ (24 recordings), at every $\tau_k$ of the task's finest grid ($k = 1, \dots, N_{\max}$: 512, 256 and 128 points), one first training pass:
1. **The input:** $z_{\tau_k+\delta}$, from the same noise trajectory as Part A's figure 1 ($u$ and $v$ of §2). B2's training input is therefore the model's one-pass repair of figure 1's corrupted answer.
2. **The pass:** $f_\theta$ at $\tau_k + \delta$, with $\sigma$ from the lab's `_pass_schedule` for $M = 2$, so that the time matches training's first pass exactly.
3. **The output:** $\hat p$ at the temperature $T_c = T$ of the sampler, decoded by argmax and by sampling, with all of the recorder's per-step metrics and scores.

$\tau_k + \delta > 1$ has no training counterpart, because training's first pass runs at $t \le 1$. This happens only on Sudoku's 512-point grid, at its first two points, which are $k = 1$ of the $N = 256$ run and $k = 1, 2$ of the $N = 512$ run. There the sampler's looped pass runs at a time at which the looped pass was never trained. These points are left empty.

**The answer $x$.**
- Sudoku and Maze: the same as in Part A.
- GSM8K: training's answers are TinyGSM programs, which the test set lacks. The stand-in is the pseudo-answer $\tilde x_i$: the final argmax decode of Part A's run `gsm8k-scratch`, $T = 0.1$, $N = 128$, seed 1, the model's best setting. It is used for both seeds and every $T$.
- In B2's figures, GSM8K's sampler curves are measured against $\tilde x$ too, so they differ from Part A's, which use each run's own final decode. B2's GSM8K recordings therefore come after that Part A run.

**Code.** This is a new mode of the shared recorder, `--from-noise`, with `--answers <recording>` for GSM8K. Pass $k$ starts from $E(z_{\tau_k+\delta})$ instead of the previous carry, and the recorder stores what it stores for a sampling run, in the same files, so the analysis reads both alike. It calls the lab's own `q_xt` (with `valid_tokens` the generated slots), `_pass_schedule` and `forward_law`. Before use, check that:
- the default mode is bit-identical on the three pilots, as after every recorder change (AGENT_DOCUMENTATION.md §4.6);
- the corrupted answer equals the analysis's $z$;
- $\sigma$ equals training's for the same $t$.

Then document the mode (NOTATION.md §3, AGENT_DOCUMENTATION.md §4.6).

**Figures** (`figures/additions/training_input/`):
- Per run: figure 1's two panels with a third line, the training input (mean and band), with the noise drawn lighter.
- The effective time $\tau'(\tau)$.
- Aggregates over the levels of §6, in the layouts of §7.

**Limits.**
- Training draws $T_c$ per update, while B2 fixes it at the sampler's $T$. $T = 0.1$ never occurs in training, and $T = 0.5$ and $T = 2$ are at the edges for Sudoku and Maze (§3). There, B2 shows what training would have shown at that temperature.
- B2 compares one marginal, the share of correct slots. An input can match it and still differ, for example in confidence (§14).
- GSM8K's $\tilde x$ is one program among many valid ones.

## 13. Estimate and procedure for Part B

| Addition | GPU | CPU | Disk |
|---|---|---|---|
| B1 | none | under 1 min | negligible |
| B2 | 24 recordings, **35–40 min**: Sudoku 4–6 min (8 × 512 passes), Maze 5–8 min (8 × 256), GSM8K about 26 min (8 × 128 passes × 2 batches × 0.645 s, plus start-up and scoring); plus about 2 min for the regression check of the recorder | about 2 min | about 0.45 GB |

Procedure, once Part A (§10) is done:
1. **B1:** run `additions.py seeds` on Part A's derived data. It writes the figures and the table of $A(k)$.
2. **B2 code:** the recorder mode, its checks and its documentation (§12).
3. **B2 recordings:** the 24 of them, in `data/additions/training_input/<model>/<tag>/`, from the same queue (`run_recordings.py --part B`): Sudoku, then Maze, then GSM8K.
4. **B2 analysis and figures:** `additions.py training-input`.
5. **Report:** the "Additions" section of the report, after Part A's findings. Add notebook entries, and update the plan with a hypothesis per addition.

## 14. Other options, not confirmed

- **Curves per slot type** (no new runs). The noise corrupts every slot type alike. The model should copy Sudoku's clues and separators and Maze's walls at once, and fill GSM8K's tail sooner than its program. The derived data (§5) already hold the types.
- **Other x axes.** `--x log1mt` puts $1 - t$ on a log axis from $1/512$ to 1, with step 0 at the left edge. `--x pass` puts the pass count $k$ on a log axis, to see whether runs with different $N$ coincide in passes rather than in $t$; it is aggregated over the passes that all the runs being averaged share.
- **B2's confidence.** Compare the mean entropy of $\hat p$ in the training input and in the sampler's state at the same $\tau$. Is the sampler's state as confident as training's inputs? The recordings already hold the entropies.
- **B2's second pass.** Also record training's second pass at $\tau$, on $c^{\mathrm{train}}_\tau$. Its prediction is what the loss trains, and it can be compared with the sampler's prediction at $\tau$. This doubles B2's cost.

## 15. Files

| Path | What | Part | In git |
|---|---|---|---|
| `PLAN.md` | This plan | A, B | yes |
| `run_recordings.py` | The queue: Part A's 88 runs; `--part B` for B2's 24 (to write) | A, B | yes |
| `analyze.py` | Part A's noise, masks, curves and aggregates (to write) | A | yes |
| `plots.py` | Part A's figures and `figures/index.html` (to write) | A | yes |
| `additions.py` | B1 and B2: curves, aggregates and figures (to write) | B | yes |
| `config_sweep.ipynb` | The report: Part A, then the additions in a section of their own (to write) | A, B | yes |
| `data/` | `recordings/` (about 0.8 GB), `derived/`, `aggregates.npz`, `queue.log`; `additions/` (B2's recordings, about 0.45 GB, and both additions' arrays) | A, B | no |
| `figures/` | Part A's PNGs and `index.html`; `additions/` for Part B. Rebuilt in minutes | A, B | no |
| `scripts/record_trajectories.py` (shared) | Gets the `--from-noise` mode for B2; its default behavior must stay bit-identical | B | yes |
