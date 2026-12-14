# Config sweep: does LAW's sampling stay in its training distribution?

Pablo's request of 2026-11-29, **revised the same day** when he restated the objective as two questions (§1; notebook 2026-11-29 17:05). This file is the plan to follow.

**Scope and status (2026-11-29, 20:50).** Pablo's decision: **Sudoku and Maze only, no GSM8K; E3 included; everything on his machine** (the RTX 2060). So E1 is 64 runs, E2 8, and E3 up to 16. Everything below about GSM8K (its runs, `--answers`, its estimate) is kept for the record but not run; the recorder refuses the probes for GSM8K. Done: the recorder options of §7 (`--replicas`, `--probe-train`, `--probe-time`, and `--time @file` for E3), in `scripts/record_trajectories.py` and `scripts/probes.py`, and their checks (§3.5, §7; `checks.py`, notebook 2026-11-29 20:50). Two details the plan left open: $C^{\mathrm{tr}}(0)$ is built on $E(x)$ at training's smallest first-pass time, $\delta + 0.001(1-\delta)$, since its own time $s - \delta$ would be negative; and E2's levels follow $K = \{1, 2, 3, 5, 10, N/4, N/2, N-1\}$, which is §4's set at $N = 128$. **Done (2026-11-30).** E1 (64 runs), E2 (8) and E3 (24) are recorded, checked and analysed. The report is `config_sweep.ipynb` and the folder's `README.md` has the commands and the results (notebook 2026-11-29 21:30 to 2026-11-30 09:34). Deviations from this plan, all in the report:
- E3 ran three clocks, not two: E2 found no time at which the sampler's states would be used better, so besides the matched clock `eff` it ran the two ends, `const1` and `lab1-const0.001`. `eff` is a running minimum, since training's curve is flat near $t = 1$ on Maze.
- The E1 card has 2 × 4 panels, so that no panel mixes two units: softness and $d_h$ were added, and $r$ has its own panel.
- E2's line cards show 4 of the 8 levels per kind, and a heatmap card shows all 8.
- The sanity checks use 99% t-intervals, and test $r = 1$ as $D_\times - D_{\mathrm{tr}} = 0$.
- $r$ is aggregated as a ratio of means.

The first version (git `16577f4`) compared how many slots of the sampler's state are right with the corrupted answer $z_t$. That compares the *inputs* of the pass at $t$, which Pablo expects to differ, and not what the network makes of them. §1.3 says what of it answers the questions and what changed: B1 is kept, B2 is folded into E1, and E2 is new.

Once the experiments have run, the results go into the research notebook and the plan (`experiments_pablo/RESEARCH_PLAN.md`: O15, H16, H17), and this folder gets a `README.md` like the other studies. Notation: [NOTATION.md](../../NOTATION.md). Paths are relative to the repo root.

## Index

1. [Questions](#1-questions): [Q1, in distribution](#11-q1-does-f_theta-map-the-samplers-state-and-the-training-input-to-the-same-distribution), [Q2, what $t$ tells the model](#12-q2-what-does-t-tell-the-model-for-tokens-and-for-soft-states), [does the first version answer them](#13-does-the-first-version-answer-them)
2. [Distances and baselines](#2-distances-and-baselines)
3. [E1: a training first pass beside the sampler's passes (Q1)](#3-e1-a-training-first-pass-beside-the-samplers-passes-q1)
4. [E2: the response to $t$ (Q2)](#4-e2-the-response-to-t-q2)
5. [E3: a clock that matches the state (optional)](#5-e3-a-clock-that-matches-the-state-optional)
6. [What stays from the first version](#6-what-stays-from-the-first-version)
7. [Runs, code and checks](#7-runs-code-and-checks)
8. [Wall-clock estimate](#8-wall-clock-estimate)
9. [Derived data, aggregation and bands](#9-derived-data-aggregation-and-bands)
10. [Figures](#10-figures)
11. [What the existing recordings already show](#11-what-the-existing-recordings-already-show)
12. [Choices to confirm with Pablo](#12-choices-to-confirm-with-pablo)
13. [Procedure](#13-procedure)
14. [Files](#14-files)

## 1. Questions

### 1.1 Q1: does $f_\theta$ map the sampler's state and the training input to the same distribution?

**Training** (`LAW_BASE.nll`, `github/law/algo.py`). One update draws $t \sim U[10^{-3}, 1]$ (antithetic) and corrupts the answer $x$ into $z_t \sim q_t(\cdot \mid x)$, the uniform forward process (§3.1).
- With probability $1 - p$ it runs one pass, $f_\theta(E(z_t), t)$, and trains its prediction of $x$.
- With probability $p$ it runs two. The first, at $t_1 = \delta + t(1-\delta)$, builds the state
  $$c^{\mathrm{tr}} = \mathrm{sg}\Big[\mathrm{softmax}\big(g(f_\theta(E(z_{t_1}), t_1))/T_c\big)\,E\Big],$$
  with its prompt slots reset to clean embeddings. The second, $f_\theta(c^{\mathrm{tr}}, t_1 - \delta)$, predicts $x$. $T_c$ is drawn uniformly from $[1/\rho, 1]$ or from $[1, \rho]$, with probability ½ each (`_carry_temperatures`, one draw per sequence).
- The loss is on the last pass only (`last_only`), and the first pass of a two-pass update runs without gradient (`prediction_grad=False`).

So:
- **the looped pass at time $s$ is trained on one kind of input only: a one-pass prediction from tokens corrupted at $s + \delta$;**
- the pass on tokens is trained directly in only $1 - p$ of the updates (10% for Sudoku and GSM8K, 25% for Maze);
- no training input is the output of a looped pass, since $M \le 2$.

| | `sudoku-hard` | `maze-hard` | `gsm8k-scratch` |
|---|---|---|---|
| $p$ (two passes) | 0.9 | 0.75 | 0.9 |
| $\delta$ = `algo.dt` $= 1/L$ | 1/180 | 1/800 | 1/512 |
| $\rho$ ($T_c \in [1/\rho, \rho]$) | 2 | 2 | 3 |
| Loss | CE | NELBO | NELBO |
| Read from | `hf/LAW-cs433/seed1/config.yaml` | `hf/LAW-cs433/maze/rho2-seed1/config.yaml` | the checkpoint's `hyper_parameters` (2026-11-29) |

All three also have `stop_gradient_between_passes`, `advance_time_between_passes` and `time_conditioning` on, no carry noise or rotation, and no mode embedding. **For GSM8K, the recordings' `config.yaml` is wrong about training:** it shows the lab script's sampling defaults (`pass_count_probabilities [0, 1]`, temperature regularization off, `pass_objective mean`). Code that emulates training must read these settings from the checkpoint.

**Sampling.** Pass $k+1$ ($k = 0, \dots, N-1$) runs at $\tau_k = \texttt{linspace}(1, 10^{-5}, N+1)[k]$ on the state $c_k$, with $c_0 = E(z)$:

$$\hat p^{\,\mathrm s}_{k+1} = \mathrm{softmax}\big(g(f_\theta(c_k, \tau_k))/T\big), \qquad c_{k+1} = \hat p^{\,\mathrm s}_{k+1}E \quad\text{(prompt slots reset)}.$$

- **Pass 1 is a training first pass at $t = 1$:** $z$ is uniform, and so is $z_1$ up to $\alpha_1 = 10^{-3}$.
- **Pass 2 gets a one-pass prediction from pure noise**, at $\tau_1 \approx 1 - 1/N$. That is a training input of the looped pass if $N = L$ (so that $1/N = \delta$) and $T \in [1/\rho, \rho]$.
- **From pass 3 on, the input is the output of a looped pass**, which training never shows.

**The condition.** Pass $k+2$ is in distribution if its input $c_{k+1}$ is distributed like the looped pass's training input at its time, $\tau_{k+1}$: a one-pass prediction from tokens corrupted at $\tau_{k+1} + \delta$. With $N = L$ that time is $\tau_k$, so the condition is

$$\mathrm{law}\big(f_\theta(c_k, \tau_k)\big) \;=\; \mathrm{law}\big(f_\theta(E(z_{\tau_k}), \tau_k)\big), \qquad z_{\tau_k} \sim q_{\tau_k}(\cdot \mid x),$$

at every pass, compared after $g$ and the softmax at the same temperature. **This is Pablo's $f(z_t) = f(c_t)$, and his reasoning is right.** Three precisions:
1. **It is an equality of distributions, not of single outputs.** The distributions are over the noise draw, the sampler's randomness and the problems: two training draws of the same $z_t$ already give different outputs. §2 deals with this.
2. **With $N \ne L$, the two next inputs are used at slightly different times.** The sampler's next pass runs at $\tau_k - 1/N$, training's looped pass at $\tau_k - \delta$: a difference of $1/N - \delta$, at most 0.03 (Maze and GSM8K at $N = 32$). The comparison stays at the same $t$, where only the input of $f_\theta$ differs.
3. **Equality is sufficient, not necessary.** A sampler whose outputs are a typical subset of training's outputs (for example, the cleanest ones) stays inside what training showed without having the same distribution. §2 measures both.

**What to expect.** The looped pass is trained to predict $x$ better than its input does, and nothing makes its output look like a one-pass prediction from tokens.
- **Early in the run, the sampler should run ahead of its clock.** One looped pass gains much more than the $1/N$ of extra answer that $z_{\tau_k}$ reveals at the next pass (Sudoku: 86.0% → 94.5% of the slots right from pass 1 to pass 2, §11). So the sampler's outputs should be cleaner than training's at the same $t$.
- **Near $t = 0$, $z_t$ reveals almost all of $x$.** On the problems the sampler gets wrong, its outputs should then be dirtier than training's; on those it solves, the two should agree again.
- **At $\tau_0 = 1$ they must agree**, a check.

### 1.2 Q2: what does $t$ tell the model, for tokens and for soft states?

After the first pass, $t$ is the model's only signal of how far sampling has gone (NOTATION.md §3, item 1). **Pablo's hypothesis (H16): $t$ tells the model how much to trust its input, and it means different things for tokens and for soft states.**
- **Tokens.** Training's input at $t$ has a share $b(t)$ of correct slots, linear in $t$ (§3.1): 27% at $t = 0.8$ on Sudoku.
- **Soft states.** Training's input at $t$ is $c^{\mathrm{tr}}$, a one-pass prediction from $z_{t+\delta}$. Its share correct, $a^{\mathrm{tr}}(t)$, need not be linear, and it is high early: one pass from pure noise already gets 86% of Sudoku's slots right (§11).
- **The sampler's state at $t$ is cleaner still**, $a^{\mathrm s}(t)$: 98% of Sudoku's slots from pass 5 on ($t \approx 0.92$ at $N = 64$; §11).

So at $t = 0.8$, training has paired the time with "27% right" for tokens and with "$a^{\mathrm{tr}}(0.8)$ right" for soft states, and the sampler hands the model a state that is 98% right.

**The model can tell the two kinds apart only by their geometry.** $E(z)$ is a vertex of the simplex image; $c = \hat pE$ lies inside it unless $\hat p$ is one-hot. At $T = 0.1$ the sampler's state is nearly a vertex (GSM8K: mean entropy 0.04 nats after one pass, NOTATION.md §4), so the model may read it as tokens.

**What is known already** (long refinement, $T = 1$, 16 problems; notebook 2026-11-23 16:12 and 16:40, 2026-11-24 11:57):
- **At $t = 1$ throughout, the sampler refines to a fixed point within 8 passes** (Sudoku 16/16, Maze 14/16). Training's tokens at $t = 1$ are pure noise, yet the model keeps improving its soft state there: it does not read a soft state at $t = 1$ as noise.
- **After a full run, $t$ changes the confidence, not the content.** With $t = 1$ for the remaining passes, $\hat p$ blurred: the mean entropy rose ×5 on Maze and ×44 on Sudoku, over 1,248 and 1,868 passes. With $t = 0$ it sharpened. The argmax was the same in both.

**What is not known:** how the response to $t$ depends on the kind and the quality of the input, and whether the lab's clock suits the sampler's states. E2 (§4) measures this. The effective time of §3.4 connects it to Q1.

### 1.3 Does the first version answer them?

| First version | What it answers | Here |
|---|---|---|
| Part A, figure 1: % correct of the sampler's state and of $z_t$ against $t$ | Neither question. It compares the *inputs* of the pass at $t$, which Pablo expects to differ (they do) | Kept, as the inputs panel: context for Q1 (§6) |
| Part A, figure 2: Hamming distance to an independent noise draw | Neither. Its expected value is fixed by figure 1's two shares (first version, §8) | Computed as a check, not a main figure (§6) |
| B1: the two seeds' error masks | Neither: where the model errs | Kept, with no new runs, between replicas and between seeds (§6) |
| B2: the training input of the looped pass, by its share of correct slots | The idea of Q1, through one marginal, shifted by $\delta$ | Folded into E1: at the same $t$ as the sampler's pass, in every run, with distances, baselines and marginals (§3) |
| (nothing) | Q2 | E2, and E3 if E2 calls for it (§4, §5) |

The 88-run grid, the aggregation levels, the bands and the small-multiple layouts are kept.

## 2. Distances and baselines

Pablo proposed a vector distance and a distribution distance. **Agreed, with one addition that matters more than the choice of distance: baselines.** A distance between one sampler output and one training output is not zero even when the two distributions are equal, because each side is random: training's noise draw, and the sampler's initial tokens and decode noise. Its size means something only next to the distance between two draws of the same side.

**Per slot**, between two outputs $a$ and $b$ of $f_\theta$ at the same $t$, same problem and same slot:

| Kind | Measure | What it compares |
|---|---|---|
| distribution | $d_{\mathrm{JS}} = \sqrt{\mathrm{JS}(\hat p^{a}, \hat p^{b})}$ and $d_{\mathrm{TV}} = \mathrm{TV}(\hat p^{a}, \hat p^{b})$, both at the sampler's $T$ | the predictions the next state is built from |
| vector, state | $d_c = \lVert \hat p^{a}E - \hat p^{b}E \rVert_2 / D_E$, with $D_E = \big(\mathbb E_{u \ne v}\,\lVert E_u - E_v\rVert_2^2\big)^{1/2}$, so that 1 means about one token apart | what the next pass reads |
| vector, network | $d_h = \big\lVert h^{a}/\lVert h^{a}\rVert_2 - h^{b}/\lVert h^{b}\rVert_2 \big\rVert_2$, with $h$ the input of the LM head $g$ | $f_\theta$'s own output, before $g$ and $T$ |

- JS and TV use the recorder's stable forms (NOTATION.md §5).
- KL is left out: it is unbounded where one side is nearly one-hot and the other is not.
- $d_{\mathrm{JS}}$, $d_c$ and $d_h$ are Euclidean distances after an embedding: for $d_{\mathrm{JS}}$, the isometric embedding in a Hilbert space of Fuglede and Topsøe. So the energy distance below is never negative in expectation, and it is zero exactly when the distributions agree: of $\hat p$, of $c$, or of the direction of $h$. TV is of negative type too, so its energy distance is also never negative.
- For $d_c$ and $d_h$ the same holds for a whole region taken as one vector, $\lVert C^a - C^b \rVert_F$, which also sees the correlations between slots. The per-slot values are stored, so both forms are a read.

**Two draws per side.** At a pass, for problem $i$:
- the sampler's outputs from two replicas $\mathrm s_1, \mathrm s_2$: two trajectories of the same problem, with different initial tokens and decode noise;
- training's outputs from two independent corruptions of $x$, $\mathrm{tr}_1, \mathrm{tr}_2$ (§3.1).

Each measure is averaged over the slots of a region $R_i$:
- cross, $D_\times$: the mean over the four pairs $(\mathrm s_a, \mathrm{tr}_r)$;
- within training, $D_{\mathrm{tr}}$: the pair $(\mathrm{tr}_1, \mathrm{tr}_2)$;
- within the sampler, $D_{\mathrm s}$: the pair $(\mathrm s_1, \mathrm s_2)$.

**Two summaries**, for each measure:
- **Same distribution?** The energy distance $\mathcal E = 2D_\times - D_{\mathrm{tr}} - D_{\mathrm s}$. It is zero when the distributions agree, and it is Q1 as Pablo stated it.
- **Inside training's spread?** The typicality ratio $r = D_\times / D_{\mathrm{tr}}$. It is about 1 when a sampler output is as far from training's outputs as they are from each other, above 1 when it lies outside their spread, and below 1 when it sits in their middle. It needs no replicas.

**Distances say how far, not in which direction.** Three marginals of each side's output say which way:
- its share of correct slots, by argmax: above training's means the sampler is ahead, below means behind;
- its entropy $H(\hat p)$: more or less confident;
- its softness $\lVert \hat pE - E_{v^{(1)}}\rVert_2 / D_E$, the distance from the state to the embedding of its own top-1 token, 0 for a token embedding.

## 3. E1: a training first pass beside the sampler's passes (Q1)

### 3.1 The training noise, its draws and the answer

**Training noise.** It is the lab's `UniformState.q_xt` (`github/law/trainer_base.py`), with the log-linear schedule of all three checkpoints (`noise.type=log-linear`, $\varepsilon = 10^{-3}$, not adaptive). It applies to every generated slot $\ell \ge P$; the prompt stays clean:

$$z_t^\ell = \begin{cases} x^\ell & \text{with probability } \alpha_t,\\ v^\ell \sim \mathrm{Uniform}(V) & \text{otherwise,}\end{cases} \qquad \alpha_t = \varepsilon + (1-\varepsilon)(1-t).$$

The replacement is drawn from the whole vocabulary ($\lvert V\rvert = 12$, $6$, $49153$), so it equals $x^\ell$ by chance with probability $1/\lvert V\rvert$. The expected share of correct slots is the line

$$b(t) = \alpha_t + \frac{1-\alpha_t}{\lvert V\rvert} = 1 - (1-\varepsilon)\Big(1 - \frac{1}{\lvert V\rvert}\Big)\,t,$$

from 8.4% (Sudoku), 16.8% (Maze) and 0.1% (GSM8K) at $t = 1$ to 100% at $t = 0$, the same for every problem, $T$, $N$ and seed. Training noises every generated slot: Sudoku's clues and separators, Maze's walls, start and goal, and GSM8K's EOS and `[PAD]` tail (`data.train_on_pad=True`).

**Draws.** Draw $r \in \{1, 2\}$ of problem $i$ fixes $u^\ell \sim U(0,1)$ and $v^\ell \sim \mathrm{Uniform}(V)$ once per slot, from `numpy.random.default_rng([20261129, task, seed, dataset index, r])`. It sets $z_t^\ell = v^\ell$ if $u^\ell < (1-\varepsilon)\,t$ and $z_t^\ell = x^\ell$ otherwise: the lab's test `rand < 1 - alpha_t`, with the same `rand` at every $t$. So:
- each draw is a monotone trajectory: a slot corrupted at $t$ is corrupted at every larger $t$;
- runs that differ only in $N$ or $T$ share their draws (common random numbers), while seeds 1 and 100 get different draws;
- the analysis can rebuild any $z_t$ without storing it.

**The answer $x$.**
- **Sudoku:** the unique solution, 89 slots (`problems.jsonl` `solution_tokens`).
- **Maze:** the labelled solution (`solution_tokens`, 400 slots), which is what training noises. A correct grid with another shortest path counts the cells that differ as wrong (NOTATION.md §5, item 8).
- **GSM8K:** there is no token-level answer. The gold is a number, and training's TinyGSM programs are not in the test set.
  - The stand-in $\tilde x_i$ is the final argmax decode of problems 0–7 in `raw_data/gsm8k-scratch/steps128_T0.1_n16_bs4_seed1_20261129-141411`, the model's best setting. That recording's batches 1–2 are those of an 8-problem run with the same seed and batch size, so no new run is needed.
  - 3 of the 8 programs are correct (problems 0, 1 and 3). Their content runs 82–195 slots before the first EOS (mean 141 of 451 generated slots).
  - $\tilde x$ is used for every GSM8K run, and every GSM8K share correct below is measured against it. At $T \ge 0.5$ the sampler writes other programs, so part of the late distance there is "another program" rather than "out of distribution" (§12).

**Regions.**
- **all** (default): all generated slots, which is what training noises.
- **content**, computed too: Sudoku's blank cells (51 per hard puzzle), Maze's open cells (about 250), and GSM8K's slots before the first EOS of $\tilde x$.

### 3.2 What is recorded

**Rows.** Each run of the sweep (§7) records 8 problems × 2 replicas, so 16 sampler rows, with the lab's sampler unmodified (`--state-update law --init tokens --time lab`).

**Probe.** At each probed pass $k+1$, at time $\tau_k$, the recorder also runs one training first pass at the same time, for every problem and draw $r$:

$$\hat p^{\,\mathrm{tr},r}_{\tau_k} = \mathrm{softmax}\big(g(f_\theta(E(z^{(r)}_{\tau_k}), \tau_k))/T\big).$$

- It goes through the lab's `forward_law` with no carry, at the sampler's own $\sigma(\tau_k)$. That $\sigma$ equals `_pass_schedule`'s for a first pass at $t_1 = \tau_k$.
- Its state $\hat p^{\,\mathrm{tr},r}_{\tau_k}E$ is the lab's `_build_carry`.
- The temperature is the sampler's, $T_c = T$, so that only the input differs.

**Probed passes:** every pass with $k \le 8$, where the sampler's state moves most; every $(N/32)$-th pass; and the last. That is about 40 per run, on a grid that nests across $N$: the 32 pass times of $\texttt{linspace}(1, 10^{-5}, 33)$, plus the first passes. Pass 1 ($k = 0$, $\tau_0 = 1$) is the check, since both sides start from pure noise there.

**Stored** in `probe_train.npz`, per probed pass, problem and slot:
- the 6 pair distances (4 cross, 2 within) for each of $d_{\mathrm{JS}}$, $d_{\mathrm{TV}}$, $d_c$ and $d_h$;
- for each training draw: the top-1 and top-2 tokens and their log-probabilities, the entropy at $T$ and at $T_c = 1/\rho$ and $\rho$ (training's range), and the softness;
- the sampler's softness. Its other marginals are in `metrics.npz`, at every pass, for both replicas, as in every recording (NOTATION.md §5);
- for Sudoku and Maze, also the full $\hat p$ of each draw ($\lvert V\rvert = 12$ and $6$), so any other comparison is a read.

### 3.3 Curves per run

For problem $i$, region $R_i$ and the probed pass at $\tau_k$:
- **Outputs.** The share correct of the sampler's output $\hat p^{\,\mathrm s}_{k+1}$, $a^{\mathrm s}_i(k)$: argmax and sampled decode, mean over the replicas. The share correct of training's, $a^{\mathrm{tr}}_i(k)$: argmax, mean over the draws.
- **Distances.** $D_\times$, $D_{\mathrm{tr}}$, $D_{\mathrm s}$, $\mathcal E$ and $r$ for each measure.
- **Marginals.** The entropy and softness of both sides, and training's entropy range over $T_c \in [1/\rho, \rho]$.
- **Inputs** (the first version's figure 1, kept): the share correct of the sampler's input $c_k$ (the argmax of $\hat p^{\,\mathrm s}_k$, and $z$ at $k = 0$) and of $z^{(1)}_{\tau_k}$, with $b(\tau_k)$.

Problems weigh equally in every mean. Replicas and draws are averaged within a problem.

### 3.4 Effective time

Training's output curve $\bar a^{\mathrm{tr}}(t)$, the mean over problems and draws, depends on $t$ alone. For a task, $T$ and seed, it is known at every probed time of the runs with different $N$, which share the draws. The **effective time** of the sampler's output at $\tau_k$ is the training time with the same share correct:

$$\tau'(\tau_k) = \big(\bar a^{\mathrm{tr}}\big)^{-1}\big(\bar a^{\mathrm s}(k)\big),$$

by linear interpolation on a monotone (isotonic) fit of $\bar a^{\mathrm{tr}}$, clipped to the range of times probed.
- $\tau' < \tau$: the sampler's output at $\tau$ is as clean as training's at the smaller time $\tau'$. The sampler runs ahead of its clock.
- $\tau' > \tau$: it runs behind.

This gives one curve per run, aggregated like the others. It turns Pablo's "a $t$ of 0.8 can mean almost correct for $c$" into a number. E2 tests what the model does with it.

### 3.5 Checks, on the pilot (§13)

- **Pass 1** ($\tau_0 = 1$): $\mathcal E$ is within its band around 0, $r \approx 1$, and the two outputs have the same share correct.
- **The draws:** the share of correct input slots is within binomial error of $b(\tau_k)$ at every probed pass.
- **Training's pass:** the probe's $\sigma$ equals `_pass_schedule`'s for $M = 1$ at $t = \tau_k$, and the training draw's state equals `_build_carry`'s.
- **The sampler is untouched:** with `--probe-train` on and one replica, the sampler's arrays are bit-identical to a plain run. The probe draws only from its own generators and runs outside the recorder's per-step hooks.
- **Sudoku and Maze:** the online distances equal those recomputed from the stored $\hat p$.

## 4. E2: the response to $t$ (Q2)

**Idea.** Hold an input fixed and change only the time it is given: one pass $f_\theta(u, t')$ for every $t'$ of a grid, for inputs of four kinds and several qualities.
- If $t$ tells the model how much to trust its input, the output departs from the input more or less depending on $t'$.
- If $t$ means different things for tokens and soft states, two inputs of the same quality respond differently to the same $t'$.

**Inputs**, for each problem (draw 1 of §3.1; $x$ as in §3.1):

| Kind | Input $u$ | Its own time | Levels |
|---|---|---|---|
| tokens $Z(s)$ | $E(z_s)$: training's first-pass input | $s$ | $s \in S = \{1, 0.8, 0.6, 0.4, 0.2, 0.1, 0.03, 0\}$; $Z(0) = E(x)$, with own time 0.001, training's smallest $t$ |
| training state $C^{\mathrm{tr}}(s)$ | $\mathrm{softmax}\big(g(f_\theta(E(z_s), s))/T\big)E$: training's looped input | $s - \delta$ | $s \in S$ |
| sampler state $C(k)$ | $c_k$: the sampler's state after $k$ passes, at $N = 128$ | $\tau_k$ | $k \in K = \{1, 2, 3, 5, 10, 32, 64, 127\}$ |
| hardened sampler state $H(k)$ | $E(y^{\max}_k)$: the argmax of $C(k)$, as tokens | $\tau_k$ | $k \in K$ |

- The prompt slots are clean in all of them.
- $Z(s)$ has the share $b(s)$ correct by construction: on Sudoku 8, 27, 45, 63, 82, 91, 97 and 100%. That brackets the sampler's states (86, 94.5 and 97.9% after 1, 2 and 5 passes, §11), so every sampler state has a token input of about the same quality.

**Times:** $t' \in \{1, 0.9, 0.8, \dots, 0.1, 0.03, 0.001\}$ (12 values), plus each input's own time. $t' = 0.001$ is training's smallest $t$ (`sampling_eps`).

**Measures**, at the run's $T$ and pooled over the problems (counts summed before dividing). $q^\ell$ is the input's weights (one-hot for tokens, $\hat p$ for soft states), and $y'^\ell$ is the output's argmax.
- **Keep:** the share of the input's correct slots ($\arg\max q^\ell = x^\ell$) that are still correct in the output. 1 − keep is the damage.
- **Repair:** the share of the input's wrong slots that the output gets right.
- **The output's share correct**, and the best $t'$ for each input, the one that maximizes it.
- **Change:** $\mathrm{JS}(\hat p'^{\,\ell}, q^\ell)$ and $\lVert \hat p'^{\,\ell}E - u^\ell\rVert_2 / D_E$, how far the pass moves the input, as a distribution and as a vector.
- **The output's entropy.**

**What would support H16:**
- **Tokens.** Keep and repair change with $t'$. Near $t' = 0$ the model copies (repair near 0). Near $t' = 1$ it discards the input, so keep and repair both fall to the level of one pass from noise. The output is best near $t' = s$.
- **Two kinds at one quality.** At the same $t'$, a sampler state and a token input with the same share correct (for example $C(5)$ and $Z(0.03)$ on Sudoku) differ in keep, repair or change. Pablo's example is $t' = 0.8$.
- **Softness as the cue.** $H(k)$ follows the tokens' curves and $C(k)$ does not. At $T = 0.1$, where $C(k)$ is nearly a vertex, the two should coincide: the sampler's state would then be read as tokens.
- **The sampler's clock.** The best $t'$ of $C(k)$ is below $\tau_k$, near the effective time $\tau'(\tau_k)$ of §3.4. Late in the run, the repair of wrong states such as $C(64)$ and $C(127)$ is near 0 at $\tau_k$ and higher at a larger $t'$: the clock freezes the errors (H14: late passes never change correctness).
- **$Z(0) = E(x)$ at $t' = 1$.** Training says tokens at $t = 1$ are noise, so a model that learned this discards even the correct answer there. The long refinement says a soft state at $t = 1$ is kept.

**Runs.** 12 recordings with `--probe-time`: 3 tasks × 4 temperatures, seed 1, $N = 128$, no replicas.
- **Sudoku and Maze** add eight problems that the model failed once, because few of the first eight are still wrong late in the run. These are the smallest indices $\ge 8$ with an incorrect final argmax decode in the held-out recordings used for O14 ($T = 1$, $N = 512$). Sudoku uses 24, 39, 59, 95, 123, 174, 187 and 197. Maze uses 9, 35, 41, 48, 49, 51, 53 and 55. [Research objectives](../RESEARCH_PLAN.md#4-objectives)
- **GSM8K** keeps its 8 problems, 5 of which are wrong at $T = 0.1$.

**Stored** in `probe_time.npz`, per input, $t'$, problem and slot: the output's top-1 token, its entropy and the two change measures; for Sudoku and Maze, also the full $\hat p'$.

## 5. E3: a clock that matches the state (optional)

**Decide after E1 and E2.** If E2 shows that the sampler's states would be used better at another time, run the sampler with that clock and look at the outcome against the lab's grid with the same seed: the accuracy at pass $N$, the settling pass $s^\star_i$ and the oscillations (NOTATION.md §5).

**Candidate clocks:**
- the effective time $\tau'(\tau_k)$ of E1, as a per-pass grid. This needs a new `--time @file`: the recorder's `--time`, with the times read from a file;
- the best $t'$ of E2's sampler states, as a grid;
- `const<v>`, which exists, at the $v$ that E2 suggests.

**Runs:** E2's problems, Sudoku and Maze, $N = 128$, the four $T$, seed 1: 16 recordings, about 10 min.

It bears on the project's main question: if a matched clock settles sooner, or lets late passes repair, the stopping rules change.

## 6. What stays from the first version

- **The inputs' share correct** (the first version's figure 1, Part A). It becomes one panel of each run's figure (§10), computed offline from the recordings and the draws. It shows how different $z_t$ and $c_t$ are, the premise of Q1. Its sampled-decode version stays as a thin line.
- **The Hamming distance to an independent noise draw** (figure 2). It is computed together with its expected value $e = a(1-b) + (1-a)\,b$, as a check that $h \approx e$, and goes to the report's appendix.
- **B1, the positional agreement $A(k)$.** It is computed between the two replicas of a seed (one problem, two independent trajectories) and, as before, between the seeds. Its check, $A \approx 0$ between the two noise draws, stays. No new runs.
- **B2 is replaced by E1**, which measures the same training input at the time of the pass that produces it, in every run. Dropped with it: its 24 separate recordings, the `--from-noise` mode, and the $\tau + \delta$ shift with its empty points on Sudoku's 512-pass grid. Its effective time is §3.4.
- **The grid of 88 runs, the aggregation levels, the bands and the layouts** (§7, §9, §10).

## 7. Runs, code and checks

**E1**, the sweep:

| Task | Model | $N$ | $T$ | Seeds | Runs | Rows per run | Batch size |
|---|---|---|---|---|---|---|---|
| Sudoku | `sudoku-hard` | 64, 128, 256, 512 | 0.1, 0.5, 1, 2 | 1, 100 | 32 | 8 problems × 2 replicas | 64 (one batch) |
| Maze | `maze-hard` | 32, 64, 128, 256 | 0.1, 0.5, 1, 2 | 1, 100 | 32 | 8 × 2 | 16 (one batch) |
| GSM8K | `gsm8k-scratch` | 32, 64, 128 | 0.1, 0.5, 1, 2 | 1, 100 | 24 | 8 × 2 | 4 (four batches) |

- **Problems.** The first 8 of the evaluation set (GSM8K test 0–7; Sudoku and Maze validation 0–7). They are the same in every run, so runs pair by problem. The two replicas of a problem sit in the same batch, so that the within-sampler distance can be computed online.
- **Seed.** It is `config.seed`, which sets the initial tokens $z$ and the decode noise but never the problems. The replicas differ through the global stream, since each row draws its own $z$.
- **Temperatures against training.** $T_c \in [1/\rho, \rho]$ is $[0.5, 2]$ for Sudoku and Maze and $[1/3, 3]$ for GSM8K. So $T = 0.1$ is outside it for all three models, and $T = 0.5$ and $T = 2$ are at its edges for Sudoku and Maze. $T = 0.5$ and $T = 2$ have never been recorded, nor Sudoku and Maze at $T = 0.1$; the closest is one 16-pass Maze run at $T = 10^{-4}$.
- **E2:** 12 recordings (§4). **E3:** up to 16, after E2.
- **Batch sizes.** The recorder's defaults. GSM8K peaks at 3.3 GiB at batch 4 without probes; the probes process one problem at a time, and the pilot measures the peak.

One E1 run:

```bash
.venv/bin/python scripts/record_trajectories.py sudoku-hard --num-examples 8 --replicas 2 --probe-train 2 \
  --steps 64 --temperature 0.1 --seed 1 \
  --out-dir experiments_pablo/config_sweep/data/recordings/sudoku-hard/steps64_T0.1_n8x2_bs64_seed1
```

GSM8K runs add `--answers raw_data/gsm8k-scratch/steps128_T0.1_n16_bs4_seed1_20261129-141411`. One E2 run, on Sudoku: `--problems 0-7,24,39,59,95,123,174,187,197 --steps 128 --probe-time`.

**New recorder options** (`scripts/record_trajectories.py`, shared). Without them the recorder must stay bit-identical.
- **`--replicas R`:** each problem $R$ times, in consecutive rows of the same batch. (`--problems` rejects repeated indices today.) Row $j$ of every array is problem $\lfloor j/R\rfloor$, replica $j \bmod R$, and `meta.json` says so.
- **`--probe-train R`** (E1): §3.2, with the draws of §3.1 at the probed passes. It needs the answer: for Sudoku and Maze it comes from the dataset; for GSM8K from `--answers <recording>`, that recording's final argmax.
- **`--probe-time`** (E2): §4, at the passes $K$ of an $N = 128$ run. The inputs $Z$ and $C^{\mathrm{tr}}$ are built per problem; $C$ and $H$ come from the trajectory.
- **Training settings** ($\rho$, $\delta$) are read from the checkpoint's `hyper_parameters`, not from the composed `config.yaml` (§1.1).
- **The probes stay off the sampler's path.**
  - They run outside the recorder's per-step hooks, which count one LM-head call per step.
  - They draw only from their own generators.
  - They use the sampler's numerics (bf16 logits, tempered in bf16), not training's float32 autocast, so that only the input differs.
- **Precision.** Pair distances are computed in float32: they are compared as means on a linear scale, and the float64 of the consecutive JS and TV serves those metrics' log-scale plots. Marginals are computed in float64, like the sampler's.
- **Afterwards, document the options** (NOTATION.md §3 and §5, AGENT_DOCUMENTATION.md §4.6 and §5.2) and log them in the notebook.

**Checks before the queue:**
- the default mode is bit-identical on the three pilots of AGENT_DOCUMENTATION.md §4.6;
- the checks of §3.5;
- for E2: $Z(s)$'s share correct is within binomial error of $b(s)$, and $C(k)$ at $t' = \tau_k$ reproduces the sampler's own pass $k+1$ bit for bit.

**The queue**, `run_recordings.py`, is still to be written, on the model of `experiments_pablo/long_refinement/run_recordings.py`. It should:
- list the runs of E1 (`--part e1`, 88) and E2 (`--part e2`, 12) with their status (done means the folder holds `meta.json`);
- record what is missing, in this order: Sudoku, Maze, GSM8K (cheapest first), and within a task by seed, $T$, $N$;
- move an incomplete folder aside (suffix `.failed-<date>`);
- refuse to start if `nvidia-smi` shows another process;
- log to `data/queue.log` and print each run's estimate (§8);
- stop after the current run when `STOP` exists in this folder.

**Where the recordings go.** E1's go to `data/recordings/<model>/<tag>/` and E2's to `data/time_response/<model>/<tag>/`. Git ignores both directories. To see one in the dashboard, copy its folder to `raw_data/<model>/` and rebuild with `scripts/build_dashboard.py`. Each replica then shows as a problem. To share the recordings, run `scripts/recordings.py --raw-dir experiments_pablo/config_sweep/data/recordings export --all`.

## 8. Wall-clock estimate

The estimate comes from the `meta.json` timings of the existing recordings on this machine (RTX 2060), and assumes that nothing else uses the GPU. Some earlier recordings took 5–8 times longer than these figures, probably because the GPU was shared.

**Cost of one row for one pass:** 4.5 ms for Sudoku (measured with 16 and 32 puzzles), 12.5 ms for Maze (16 mazes), and 0.16 s for GSM8K (0.645 s per batch of 4, of which two thirds is the recorder's float64 metrics over the 49k-token vocabulary).

| Task | E1 sampler (16 rows per pass) | E1 probes (~40 passes per run, 16 training rows) | E1 per run on top (start-up, checkpoint, scoring) | **E1 total** | **E2** (4 runs) |
|---|---|---|---|---|---|
| Sudoku | 7,680 passes: 9 min | 1–2 min | about 10 s × 32: 5 min | **15–20 min** | **3 min** |
| Maze | 3,840 passes: 13 min | 4–5 min | about 10 s × 32: 5 min | **20–25 min** | **8 min** |
| GSM8K | 1,792 passes: 77 min | 40–70 min | 14 s × 24, plus scoring up to 7,168 programs per $(T, \text{seed})$ at $T \ge 1$: 15 min | **2.2–2.7 h** | **40 min** |

- **GSM8K's probes, per probed pass:** about 0.9 s for the 16 training forwards; 1–2.5 s for their float64 marginals (three entropies); 0.5–1 s for the 48 pair distances and the state matmuls $\hat pE$.
- **E2, per run:** about 420 forwards (32 inputs × 13 times, plus the 8 that build $C^{\mathrm{tr}}$), with 16 problems for Sudoku and Maze and 8 for GSM8K.
- **Total: about 3.5–4.5 h**, plus about 15 min of pilots and regression checks. Sudoku and Maze take about 1 h of it, and the procedure runs them first (§13). The first version needed 1.2–1.4 h, plus 35–40 min for B2.
- **Cuts, if needed:** no replicas for GSM8K (−1 h; no $\mathcal E$ there, only $r$), or GSM8K at $T = 0.1$ and $1$ only (−1.2 h).
- **Analysis:** about 15 min on the CPU. **Disk:** about 2.5 GB for E1 (the sampler arrays double with the replicas) and 0.5 GB for E2.

## 9. Derived data, aggregation and bands

**Derived data.** `analyze.py` writes `data/derived/<model>/<tag>.npz` for each E1 run. It holds:
- the times $\tau_k$, the probed passes, and $\lvert R_i\rvert$ for each problem and region;
- the curves of §3.3 for each region and decoder ($a^{\mathrm s}$, $a^{\mathrm{tr}}$, $D_\times$, $D_{\mathrm{tr}}$, $D_{\mathrm s}$, $\mathcal E$, $r$, entropies, softness, the inputs' shares), and the effective time $\tau'$;
- the masks of the inputs panel as `np.packbits`, figure 2's check ($h$ and $e$) and B1's $A(k)$;
- the slot type of every slot: Sudoku clue, blank or separator; Maze wall, open, start, goal or labelled path; GSM8K program, EOS or `[PAD]`;
- the analytic $b(\tau_k)$ and the run's settings.

`time_response.py` writes, for each E2 run, keep, repair, the output's share correct, change and entropy per input and $t'$, pooled and per problem. `data/aggregates.npz` holds every aggregate curve and band, on the common grid. Together with the recordings, which keep every metric of NOTATION.md §5 and, for Sudoku and Maze, the whole $\hat p$ of both sides, any later plot is a read, with no GPU.

**Aggregation levels for E1**, in Pablo's order. Each aggregate is a macro-average, the unweighted mean of its children's curves:

| Level | Averaged over | Plots | Children per plot |
|---|---|---|---|
| 0 | (one run) | 88 | its 8 problems |
| 1 | $N$ | 24 (task × $T$ × seed) | 4 runs (GSM8K 3) |
| 2 | $T$ | 6 (task × seed) | 4 |
| 3 | task | 2 (seed) | 3 |
| 4 | seed | 1 | 2 |

So at level 3 the GSM8K curve weighs as much as the Sudoku one, although it averages 12 runs and Sudoku's averages 16. E2 aggregates over $T$ (one plot per task) and then over the tasks.

**A common $t$ grid.** Runs with different $N$ have different grids, but the grids nest: the $\tau$ of an $N$-step run are every $(512/N)$-th point of $\texttt{linspace}(1, 10^{-5}, 513)$. Map them by index, not by float; the probed passes are a subset of the same grid. Between its own points a run's curve holds its last value, because the state after a pass is what the sampler keeps until the next pass updates it. Do not interpolate linearly: that would invent states between passes. Each problem's curve is put on the grid first, and then averaged.

**Bands.**
- **Level 0:** the 95% bootstrap percentile interval of the mean over the 8 problems (2,000 resamples). Replicas and draws stay with their problem.
- **Levels 1–4:** the same interval for the macro-average, from a cluster bootstrap. Each resample draws a task's 8 problems once and uses that draw in every run of the task (every $T$, $N$ and seed), because the same 8 problems appear in all of them. Tasks are resampled independently. The band therefore carries the problem-level uncertainty through every average and respects the pairing.
- **What the band leaves out:** the spread across the children. $N$, $T$ and the task are design choices, not random samples, and there are only 2 seeds. That spread is drawn instead as thin lines, one per child, under the bold macro-average. The option `--band spread` draws ±1 SD across the children instead.
- **Memory:** run the bootstrap one quantity at a time, in float32 (88 runs × 2,000 × 513 values is 360 MB per quantity).

## 10. Figures

**E1, one card per run** (2 × 3 panels; $t$ from 1 to 0, left to right, in sampling order as in the dashboard; one color per side, the same in every figure):
1. **Inputs at $t$:** % correct of the sampler's state and of $z_t$, with $b(t)$ dashed (the first version's figure 1).
2. **Outputs at $t$:** % correct of the sampler's output and of training's.
3. **Confidence:** the entropy of both outputs, with training's range over $T_c \in [1/\rho, \rho]$ shaded, and the softness.
4. **$d_{\mathrm{JS}}$:** $D_\times$ in bold, $D_{\mathrm{tr}}$ and $D_{\mathrm s}$ thin.
5. **$d_c$:** the same.
6. **Same distribution, inside the spread:** $\mathcal E$ for $d_{\mathrm{JS}}$ and $d_c$, and $r$.

$d_{\mathrm{TV}}$ and $d_h$ go to the report's appendix and stay in the derived data. **Count:** 88 run cards + 33 aggregate cards = 121.

**E1 small multiples**, one set per quantity: inputs, outputs, $d_{\mathrm{JS}}$, $d_c$, $\mathcal E$, $r$. They share their axes.
- **A grid with margins, one per task × seed** (6 per quantity):
  - Rows are $T$ and columns are $N$, so a task's 12–16 runs sit side by side.
  - An extra column, "all N", holds the four level-1 aggregates.
  - An extra row, "all T", holds the average over $T$ at each $N$ (cheap, and not requested), and its corner holds the level-2 aggregate.
  - It works like a pivot table with totals.
- **The overview** (1 per quantity):
  - Rows are seed 1, seed 100 and both seeds; columns are Sudoku, Maze, GSM8K and all tasks.
  - The seed × task cells are level 2, the "all tasks" column is level 3, and the corner is level 4.
  - The bottom row's task cells (both seeds, per task) are an extra.

So the whole hierarchy fits in 7 figures per quantity, 42 in all.

**E2:**
- One card per (task, $T$): rows keep and repair, the output's share correct, change and entropy; columns the four input kinds. Lines are input levels, with a marker at each input's own time. 12 cards, plus 3 per-task aggregates over $T$ and 1 over the tasks.
- **The matched comparison**, per task: tokens and the sampler's state at the same quality (inputs whose shares correct differ by less than 2 points), keep and repair against $t'$ on the same axes.
- **The clock**, per task: each sampler state's best $t'$ and effective time $\tau'$ (§3.4) against the lab's $\tau_k$.

**Files.** `plots.py` also writes `figures/index.html`, a static page: the overviews first, then the grids task by task, then E2, then a table that links every card. Names follow the hierarchy: `figures/e1/runs/<task>/seed<s>/T<T>_N<N>.png`, `figures/e1/agg_N/...`, `figures/e1/grids/<quantity>/<task>_seed<s>.png`, `figures/e1/overview_<quantity>.png`, `figures/e2/<task>/T<T>.png`.

**Options:** `--region content`, `--band spread`, `--x log1mt` ($1 - t$ on a log axis from $1/512$ to 1, which spreads out the first passes), `--x pass` (the pass count on a log axis, to see whether runs with different $N$ coincide in passes rather than in $t$), and curves per slot type. The noise corrupts every slot type alike, while the model should copy Sudoku's clues and Maze's walls at once.

**The report** is `config_sweep.ipynb`, findings first, like the other studies: Q1 (E1), then Q2 (E2, E3), then the kept analyses (figure 2's check, B1).

## 11. What the existing recordings already show

**The inputs, already.** The existing recordings give the inputs panel in part. Below, the decoded tokens (argmax, all generated slots, mean over problems) after $k$ passes are compared with the training noise at the same $\tau_k$. Read-only computation on 2026-11-29:

| Recording | Model / noise, %: $k = 0$ | 1 | 2 | 5 | $N/2$ | $N$ |
|---|---|---|---|---|---|---|
| `sudoku-hard` 32 × 64, $T = 1$ | 8.2 / 8.4 | 86.0 / 9.9 | 94.5 / 11.3 | 97.9 / 15.6 | 97.9 / 54.2 | 97.7 / 100 |
| `maze-hard` 16 × 64, $T = 1$ | 16.0 / 16.8 | 98.7 / 18.1 | 98.7 / 19.4 | 98.8 / 23.3 | 99.5 / 58.4 | 99.5 / 100 |
| `gsm8k-scratch` 16 × 128, $T = 0.1$ (share equal to the final argmax) | 0.0 / 0.1 | 86.3 / 0.9 | 87.9 / 1.7 | 92.2 / 4.0 | 99.9 / 50.1 | 100 / 100 |

After one pass, the content slots are 75.6% right (Sudoku blank cells), 98.0% (Maze open cells) and 62.4% (GSM8K program). The sampled decode is within 6 points of the argmax in all three.

- **The sampler's state is far ahead of the training noise from the first pass on.** This is the premise of Q1, not its answer: the question is what $f_\theta$ makes of the two inputs. In between, the sampler's curve is a plateau near its final value and the noise's is a diagonal.
- **On a linear $t$ axis the rise is invisible.** It happens within the first passes, at $t \ge 1 - 5/N$, which is 1% of the axis at $N = 512$. Hence the dense early probes (§3.2) and the option `--x log1mt`.
- **Figure 2 is determined by figure 1.** The noise is drawn independently of the sampler, so the expected distance, given the model's mask, is $e = a(1-b) + (1-a)\,b$, and the measured $h$ scatters around it. Hence §6.
- **On Q2,** the long refinement (§1.2): at $t = 1$ the sampler still refines a soft state to a fixed point, and after a full run $t$ changes the confidence of $\hat p$, not its argmax.
- **Verified for this plan** (2026-11-29): the training settings of the three checkpoints (§1.1), and the GSM8K stand-in answer, which already exists (§3.1).

## 12. Choices to confirm with Pablo

| Choice | Made here | Alternative |
|---|---|---|
| What Q1 compares | the outputs of $f_\theta$ at the same $t$, $f_\theta(c_k, \tau_k)$ against $f_\theta(E(z_{\tau_k}), \tau_k)$, as Pablo wrote it (§1.1) | B2's: the inputs of the looped pass at the same $\tau$, with training's produced at $\tau + \delta$ |
| Training side's temperature | $T_c = T$, so only the input differs; the entropy is also stored at $T_c = 1/\rho$ and $\rho$ | $T_c$ drawn as in training |
| Within-sampler baseline | 2 replicas per problem in each run, which gives $\mathcal E$ | none: $r$ only (GSM8K −1 h) |
| Training draws | 2 per problem | 4: a tighter $D_{\mathrm{tr}}$, at twice the probe cost |
| Probed passes | about 40 per run (§3.2) | every pass (GSM8K +1.5–2 h) |
| GSM8K's answer | $\tilde x$ from the existing recording, for every run (3 of 8 programs correct) | each run's own final argmax: a plain run first for each configuration (+50 min), and a training side that changes from run to run |
| E2's problems | the sweep's 8, plus 8 that the model failed once (Sudoku, Maze) | the sweep's 8 only, with few wrong slots late in the run |
| E2's sampler run | $N = 128$, seed 1 | another $N$, or both seeds (×2) |
| Default region | all generated slots; content computed too | content slots |
| Bands of the aggregates | the 95% CI of the macro-average (cluster bootstrap over problems), with thin child lines | ±1 SD across the children (`--band spread`) |
| The first version's figure 2 | a check in the report's appendix | a main figure |
| Recordings | `data/`, outside the dashboard | `raw_data/`, so the dashboard shows them all |
| E3 | decided after E2 | — |

## 13. Procedure

0. **Checks.**
   - `nvidia-smi` shows no other process.
   - The three checkpoints are downloaded (`.venv/bin/python scripts/registry.py`), and the Sudoku and Maze datasets are in `data_cache/`.
   - Neither `scripts/record_trajectories.py` nor a lab repo has changed since the last faithfulness checks (2026-11-29 for `gsm8k-scratch`; 2026-11-16 and 2026-11-17 for Sudoku and Maze). If one has, rerun the check (AGENT_DOCUMENTATION.md §4.6).
1. **Code.** The recorder options of §7, their checks (§3.5, §7) and their documentation. Commit them before any run of the sweep.
2. **Queue and pilot.** Write `run_recordings.py`. Then record a pilot: for each task, the smallest $N$ at $T = 1$ with seed 1, with E1 (about 3 min), and E2 on Sudoku at $T = 1$ (about 1 min). Run the checks and time the runs; update §8 if the timings differ.
3. **Analysis, on the pilot.** Write `analyze.py` (E1, the inputs panel, figure 2's check and B1) and `time_response.py` (E2), then `plots.py`, starting with the pilot's cards. **Show them to Pablo before the rest.**
4. **Sudoku and Maze.** E1 (64 runs) and E2 (8 runs), about 1 h, in the background. Write a notebook entry when it starts.
5. **GSM8K.** E1 (24 runs) and E2 (4 runs), about 3 h; it can run overnight.
6. **The full analysis and figures** (about 15 min). Look at the overviews first.
7. **E3:** decide with Pablo, from E2's results.
8. **Report and bookkeeping.**
   - Write the report and notebook entries with the results.
   - Update the research plan: O15, H16, H17, the status and the next steps.
   - Write `README.md` for this folder.
   - Update the study lists in `experiments_pablo/AGENTS.md`, `experiments_pablo/README.md` and the root `AGENTS.md`.

## 14. Files

| Path | What | In git |
|---|---|---|
| `PLAN.md` | This plan | yes |
| `run_recordings.py` | The queue: `--part e1` (88 runs), `--part e2` (12), later `--part e3` (to write) | yes |
| `analyze.py` | E1's curves, the inputs panel, figure 2's check, B1, and the aggregates (to write) | yes |
| `time_response.py` | E2's curves and aggregates (to write) | yes |
| `plots.py` | All figures and `figures/index.html` (to write) | yes |
| `config_sweep.ipynb` | The report (to write) | yes |
| `data/` | `recordings/` (E1, about 2.5 GB), `time_response/` (E2, about 0.5 GB), `derived/`, `aggregates.npz`, `queue.log` | no |
| `figures/` | The PNGs and `index.html`. Rebuilt in minutes | no |
| `scripts/record_trajectories.py` (shared) | Gets `--replicas`, `--probe-train`, `--probe-time` and `--answers`; its default behavior must stay bit-identical | yes |
