# Notation, LAW sampling and trajectory metrics

This file is the shared vocabulary for writing about LAW. It covers Pablo's notation and its equivalents in the paper (arXiv 2610.30068, [`related_work/2610.30068.pdf`](related_work/2610.30068.pdf)) and in the lab's code (`github/law/`). It also gives the sampling procedure, checked against both, and defines the per-step quantities recorded for the stopping-time study. **Last checked: 2026-11-14**, against the paper (v3) and `github/law` at `3055c55`; the Sudoku parts (§2, §5 item 7) and the variants of the state update and of the initial state (§3) were added on 2026-11-16 against the same versions, and the Maze parts (§2, §5 item 8) on 2026-11-17, against the same code and the Maze checkpoints of `hf/LAW-cs433` at `acdfd24`. Step 0 (§5) was added on 2026-11-17, and its note on the prompt slots the same day. The stopping rules (§5) were added on 2026-11-18, and the settling pass that judges them since 2026-11-24. The probes of the training distribution (§5, last subsection) and the `@file` clock (§3) were added on 2026-11-29, against `github/law` at `3055c55` and the checkpoints' own `hyper_parameters`.

## Index

1. [How to use this file](#1-how-to-use-this-file)
2. [Symbols: Pablo, paper, code](#2-symbols-pablo-paper-code)
3. [LAW sampling, step by step](#3-law-sampling-step-by-step), [variants of the state update](#variants-of-the-state-update) (`flow`) [of the initial state](#variants-of-the-initial-state) (`gauss`) and [of the time conditioning](#variants-of-the-time-conditioning) (`const1`, `lab<M>-const1`)
4. [Check of the diagram `related_work/Diffusion_Loopholing_LAW.html`](#4-check-of-the-diagram)
5. [Trajectory metrics (what `raw_data/` holds)](#5-trajectory-metrics), [stopping rules and settling](#stopping-rules-and-settling) simulated on them, and [probes of the training distribution](#probes-of-the-training-distribution) (`--probe-train`, `--probe-time`)
6. [What the recorder stores, and why not the full $\hat p$](#6-what-the-recorder-stores-and-why-not-the-full-p)

## 1. How to use this file

- Write math about LAW in Pablo's notation, in LaTeX (`$...$` inline, `$$...$$` for display). When the paper or the code uses a different symbol, look it up in §2.
- §5 defines every quantity stored in `raw_data/`. AGENT_DOCUMENTATION.md §5.2 gives the array names and shapes. To change a definition, edit §5 first, then `scripts/record_trajectories.py`, and log the change in the research notebook (Pablo's: `experiments_pablo/RESEARCH_NOTEBOOK.md`).
- Edit in place. Keep the "Last checked" line current when you re-check against a new paper version or lab commit.

## 2. Symbols: Pablo, paper, code

The sequence has $L = 512$ slots: the prompt fills slots $\ell < P$, and the model generates slots $\ell \ge P$. $V$ is the vocabulary, with $|V| = 49153$ (SmolLM's 49152 tokens plus the `[PAD]` token the lab adds; EOS is id 0, `[PAD]` is id 49152). The embedding dimension is $d = 768$. $N$ is the number of sampling steps (= NFE), and $n = N, \dots, 1$ counts them down.

**Sudoku** (hard puzzles, `tiny-loop` backbone: 8 DiT blocks, $d = 512$) has $L = 180$ and $|V| = 12$: token 0 is an empty cell, 1–9 are digits, 10 is the row separator and 11 is BOS. The prompt $[\mathrm{BOS}]\,Z\,[\mathrm{BOS}]$ fills $\ell < P = 91$, where $Z$ is the puzzle written as 9 rows of 9 cells with a separator between consecutive rows (89 tokens). The 89 generated slots hold the solution in the same layout: generated slot $10r + c$ is cell $(r, c)$, with $r, c = 0, \dots, 8$, and slot $10r + 9$ ($r < 8$) is a separator. Everything else in this file applies unchanged.

**Maze** (Maze-Hard on $20 \times 20$ grids, `maze-loop` backbone: 8 DiT blocks, $d = 256$, 8 heads) has $L = 800$ and $|V| = 6$: token 1 is a wall `#`, 2 an open cell `.`, 3 the start `S`, 4 the goal `G` and 5 a path cell `o`; token 0 is reserved and never in the data, but the uniform prior draws it. The prompt fills $\ell < P = 400$: the maze $M$, written row by row with no separator, BOS or EOS. The 400 generated slots hold the same grid with one shortest path from S to G marked `o` (the label $X$): generated slot $20r + c$ is cell $(r, c)$, with $r, c = 0, \dots, 19$. Everything else in this file applies unchanged.

| Pablo | Meaning | Paper (§2–3, Algo. 1) | Code (`github/law/`) |
|---|---|---|---|
| $z$ | tokens, one per slot: the prompt, then tokens drawn uniformly at random | $z_{t_N}$ (rows are one-hot vectors in $\mathcal V^L$), $z^\ell_{t_N} \sim \mathrm{Cat}(\cdot\,;\tfrac{1}{\lvert V\rvert}\mathbf 1)$; clean data is $x$ | `model.prior_sample` then `_project_prefix`, in `LAWSampler.init_state` (`samplers.py`) |
| $E$ | embedding table, $\lvert V\rvert \times d$ | $E_\theta$ | `backbone.vocab_embed.matrix` (`models/dit.py`, `EmbeddingLayer`) |
| $E(z)$ | embedding lookup | $z E_\theta$ (a one-hot matrix times $E_\theta$) | `vocab_embed(xt)`, first pass only |
| $f_\theta$ | the transformer | $f_\theta(\cdot, t)$, **conditioned on the time $t$** | `DIT.forward` (12 `DDiTBlock`s), adaLN-conditioned on $\sigma(t) = -\log\alpha_t$ |
| $h$ | hidden state output by the transformer | $h_t$, the final-layer hidden representation | output of the last block (`hidden` in `DIT.forward`) |
| $g(h)$ | projection of $h$ to logits | $g_\theta$, the "LM head (an affine projection)" | `output_layer` (`DDiTFinalLayer`): LayerNorm, then an adaLN shift and scale computed from $t$, then a Linear layer. In the code, $g$ therefore depends on $t$ too. |
| $T$ | temperature | $T$ | `sampler.temperature_schedule=constant-T`, applied by `apply_temperature` (`models/dit_loop.py`). Not to be confused with `config.algo.T`, the number of discrete time steps (0 = continuous time). |
| $\hat p = \mathrm{softmax}(g(h)/T)$ | probabilities over $V$, one vector per slot | $x_\theta(c_{t_n}, t_n; T)$, the denoiser's prediction; $\hat x$ at the last step | `log_p` in `LoopDiT.forward_carry`; `probs` in `_build_carry` |
| $c = \hat p\,E$ | soft state: probability-weighted average of embeddings | SC (self-conditioning) state, computed by the Expected Embedding state map $\Phi^{\mathrm{E.E.}}_\theta(h;T) = \mathrm{softmax}(g_\theta(h)/T)\,E_\theta$ (eq. 8) | `carry`, from `LoopDiT._build_carry` |
| $c_n$ | soft state fed to the pass at step $n$ | $c_{t_n}$ | `state.trajectory.carry` |
| sample/decode | turn the last $\hat p$ into tokens | decoder $\eta$: $\eta_{\mathrm{raw}}$ samples, $\eta_{\max}$ takes the argmax (eq. 9) | `sampler.noise_removal`: `ancestral` = $\eta_{\mathrm{raw}}$ (the GSM8K setting), `greedy` = $\eta_{\max}$ |
| (none) | time grid | $t_n = n/N$: from $t_N = 1$ down to $t_1 = 1/N$ | `timesteps = linspace(1, 1e-5, N+1)`, i.e. $t_n \approx n/N$ |
| (none) | noise level seen by $f_\theta$ | implicit in $t$ | $\sigma(t) = -\log\alpha_t$, with log-linear $\alpha_t = 10^{-3} + (1 - 10^{-3})(1-t)$ |

The paper writes $x_\theta(u, t; T) = \mathrm{softmax}(g_\theta(f_\theta(u, t))/T)$ for the prediction from any input $u \in \mathbb R^{L\times d}$. So Pablo's $\hat p$ at step $n$ is $x_\theta(c_n, t_n; T)$.

## 3. LAW sampling, step by step

Pablo's seven steps (2026-11-14), with the conditioning and indices written out:

$$
\begin{aligned}
&\text{1.}\quad c_N = E(z), \qquad z^\ell = \text{prompt token for } \ell < P, \qquad z^\ell \sim \mathrm{Uniform}(V) \text{ for } \ell \ge P\\
&\text{for } n = N, N-1, \dots, 1:\\
&\text{2.}\quad h = f_\theta(c_n,\, t_n), \qquad t_n = n/N\\
&\text{3.}\quad \hat p_n = \mathrm{softmax}\big(g(h)/T\big) \qquad \text{(over } V\text{, separately for each slot)}\\
&\text{4.}\quad c_{n-1} = \hat p_n\, E \qquad (\text{only if } n \ge 2)\\
&\text{5.}\quad c^\ell_{n-1} \leftarrow E(z^\ell) \quad \text{for the prompt slots } \ell < P\\
&\text{6.}\quad \text{repeat from 2 with } n - 1\\
&\text{7.}\quad \text{after step 3 at } n = 1: \quad y^\ell \sim \hat p^{\,\ell}_1 \ (\eta_{\mathrm{raw}}), \qquad \text{answer} = \mathrm{detokenize}(y^{P}, \dots, y^{L-1})
\end{aligned}
$$

**Verdict: the procedure is correct.** It is the paper's Algorithm 1 and what `LAWSampler.step` executes. The details it leaves implicit:

1. **Time conditioning (missing from step 2).** $f_\theta$ gets $t_n$ at every pass, and in the code $g$ does too, through adaLN. After the first pass the input holds no tokens, so $t_n$ is the model's only signal of how far sampling has progressed. Write $h = f_\theta(c_n, t_n)$.
2. **Where $z$ comes from.** For the generated slots, $z$ is drawn uniformly from all $\lvert V\rvert$ tokens, special ones included. It is not masks or zeros. $c_N$ is therefore the only state that sits exactly on token embeddings (vertices of the simplex image). At $t_N = 1$ the model was trained to treat the input as pure noise ($\alpha_1 = 10^{-3}$).
3. **Counting.** There are $N$ passes ($N$ NFE), $N - 1$ state updates and $N$ predictions $\hat p_N, \dots, \hat p_1$; only the last one is decoded. The recorder numbers passes $s = 1, \dots, N$ in sampling order, so $s = N - n + 1$, and pass $s$ runs at $t_{N-s+1} \approx 1 - (s-1)/N$.
4. **One temperature.** The same $T$ is used for the state (step 4) and the decode (step 7): "the state map and the decoder share the temperature $T$" (Algo. 1). The sampler sets `carry_temperature = temperature = T`.
5. **Prompt slots** (step 5). `_project_prefix_embedding` overwrites them inside the state map with $E(z^\ell)$. After decoding, `_project_prefix` puts the prompt tokens back. Their predictions are computed but never used.
6. **Decoder.** GSM8K, Sudoku and Maze use $\eta_{\mathrm{raw}}$ (sampling; `noise_removal=ancestral`), as in the paper. The code samples with the Gumbel-max trick on bf16 probabilities.
7. **Settings of this checkpoint that change the formulas** (the Sudoku and Maze checkpoints have the same three):
   - `model.embed_norm=false`, so $c = \hat p E$ exactly. With `embed_norm=true`, `_build_carry` would also project $c$ onto a sphere.
   - `model.mode_embedding=False` (the paper uses a mode embedding only on OWT). Otherwise $f_\theta$ would also receive a "first pass vs. looped" flag.
   - Sampling uses the EMA weights.
8. **Numerics.**
   - The backbone runs under bf16 autocast (`DIT.forward`), so the logits $g(h)$ are bf16.
   - The sampler divides them by $T$ in bf16 too (`apply_temperature`). bf16 keeps 8 significant bits, so at $T = 0.1$ the tempered logits are coarsely rounded: a value near 200 is rounded to the nearest integer. Measured in the first recording (2026-11-14): the top-1 vs top-2 gap of $g(h)/T$ has a median of 184, and 93% of these gaps are whole numbers.
   - $\hat p$ for the state is then a softmax rounded to bf16 and cast to fp32 before the product with $E$.
   - The recorder computes its metrics in float64 from exactly these bf16 tempered logits.

Training, for reference (not part of sampling): this checkpoint is Duo fine-tuned with LAW for 50k steps at batch 512. Each update draws $M = 2$ passes with probability $0.9$, otherwise $M = 1$. The first pass sees corrupted tokens $z_t E$, and the second sees $\mathrm{sg}[\Phi^{\mathrm{E.E.}}_\theta(f_\theta(z_tE, t); T)]$ at time $t - \delta$, with $\delta = 1/512$. The NELBO loss is applied to the last pass only. The state's temperature is drawn at random with $\rho = 3$ (eq. 12). Training also covers the padding (`data.train_on_pad=True`), so the model is trained to predict the whole canvas after the prompt: the program, one EOS, then `[PAD]`.

### Variants of the state update

Step 4 moves the state all the way to the expected embedding of the prediction. The recorder can replace that step (`record_trajectories.py --state-update`, AGENT_DOCUMENTATION.md §4.6). It swaps the carry between two steps of the lab's sampler and leaves the sampler itself unmodified:

| `--state-update` | Step 4 becomes | Origin |
|---|---|---|
| `law` (default) | $c_{n-1} = \hat p_n E$ | the lab's sampler (Algorithm 1) |
| `flow` | $c_{n-1} = \dfrac{t_{n-1}}{t_n}\,c_n + \Big(1 - \dfrac{t_{n-1}}{t_n}\Big)\,\hat p_n E$ | Pablo, 2026-11-16 |

**`flow`** in Pablo's words: with $t = t_n$ the time of the current pass, $s = t - 1/N$ the next one's, $c_t = c_n$ its input and $\hat c_0 = \hat p_n E$ the predicted clean embedding, feed the next pass

$$c_s = \frac st\,c_t + \Big(1 - \frac st\Big)\,\hat c_0 .$$

- This is an Euler step from $t$ to $s$ of a flow-matching sampler with $x_0$-prediction, on the straight path from the noise ($t = 1$) to the clean embedding ($t = 0$): the velocity estimate is $(c_t - \hat c_0)/t$, and $c_s = c_t - (t - s)\,(c_t - \hat c_0)/t$.
- With $t_n = n/N$, $s/t = (n-1)/n$: each step moves the state $1/n$ of the way to $\hat p_n E$. The code takes $t$ and $s$ from the sampler's own grid ($t_n = 1 - (N-n)(1-10^{-5})/N$), the times the model is conditioned on, which moves $s/t$ off $(n-1)/n$ by at most 0.13% (at $N = 256$). `meta.json` stores every ratio (`state_update_ratio`).
- The first update starts from $c_N = E(z)$, the embeddings of the random tokens, so the noise fades out over the whole run instead of being replaced after the first pass. The last pass is decoded from $\hat p_1$ as before (its $s = 0$ would give $c_0 = \hat c_0$). Prompt slots keep their clean embeddings.
- **The state is still an expected embedding.** $E$ is linear and `embed_norm` is off, so $c_n = q_n E$ with $q_N = \delta_z$ (one-hot on the random tokens) and $q_{n-1} = \tfrac{n-1}{n}\,q_n + \tfrac1n\,\hat p_n$. Unrolled, on the exact grid:

  $$c_n = \frac nN\,E(z) + \sum_{m=n+1}^{N} \frac{n}{m(m-1)}\,\hat p_m E ,$$

  a mixture of the initial noise (weight $n/N$) and every past prediction, weighted towards the recent ones ($\tfrac1{n+1}$ for $\hat p_{n+1}$). The last pass still sees $1/N$ of $E(z)$, and half of its input is $\hat p_2 E$.
- LAW never sees such inputs in training: its second pass gets $\hat p E$ of the first pass, with no noise mixed in.

### Variants of the initial state

Step 1 starts from the embeddings of random tokens, the vertices of the simplex image. The recorder can replace that start (`record_trajectories.py --init`, AGENT_DOCUMENTATION.md §4.6). It hands $c_N$ to the first pass as its carry; with replace injection the transformer then reads $c_N$ instead of $E(z)$ (`DIT._inject_carry`). $z$ is still drawn, so the global RNG stream and the final-decode noise stay the lab's, and is otherwise unused.

| `--init` | Step 1 becomes | Origin |
|---|---|---|
| `tokens` (default) | $c_N = E(z)$, with $z^\ell \sim \mathrm{Uniform}(V)$ | the lab's sampler (Algorithm 1) |
| `gauss` | $c^\ell_N = q^\ell E$, with $q^\ell = \mathrm{softmax}(\varepsilon^\ell / T)$ and $\varepsilon^\ell \sim \mathcal N(0, I_{\lvert V\rvert})$ | Pablo, 2026-11-16 |

**`gauss`** ("random combinations of tokens"): every generated slot $\ell \ge P$ starts from a random point $q^\ell$ inside the simplex, so $c^\ell_N$ is a random convex combination of all the embeddings instead of a single one. Prompt slots keep $E(z^\ell)$.

- $\varepsilon$ has unit variance, and $T$ is the run's temperature, the one of step 3. So $\varepsilon / T$ has standard deviation $1/T$, and $T$ alone sets how concentrated $q$ is. At the settings run so far (the recorder stores these statistics in `meta.json`, `init_stats`):

  | Setting | Largest weight $\max_v q^\ell_v$, mean | Entropy $H(q^\ell)$, mean | About |
  |---|---|---|---|
  | GSM8K, $\lvert V\rvert = 49153$, $T = 0.1$ | 0.69 | 0.99 nats (at most 10.80) | 3.4 tokens per slot, one of them dominant |
  | Sudoku, $\lvert V\rvert = 12$, $T = 1$ | 0.29 | 2.09 nats (at most 2.48) | 8 of the 12 tokens |

  For GSM8K at $T = 1$, $q$ would be nearly uniform (entropy 10.30 nats) and $c_N$ close to the mean embedding $\tfrac1{\lvert V\rvert}\mathbf 1^\top E$.
- With `--state-update flow` the flow starts from this $c_N$: in the unrolled formula above, $q_N = \mathrm{softmax}(\varepsilon / T)$ instead of $\delta_z$, so every later state keeps a share $n/N$ of the random mixture.
- The first pass still runs at $t_N = 1$, where training showed the model only token embeddings $z_t E$. A mixture of embeddings is what the later passes see ($\hat p E$), but never at $t = 1$, and the time conditioning is unchanged.
- A carry at the first pass also sets the "looped" flag of `CarryContext`. It has no effect here, because `model.mode_embedding=False` (§3, item 7); the recorder refuses `--init` for a model with a mode embedding.

### Variants of the time conditioning

Step 2 conditions pass $n$ on $t_n$, which falls from $1$ (noise) to about $1/N$. The code reads it from the sampler's grid, $t_n = 1 - (N-n)(1-10^{-5})/N$ (`state.timesteps`, `torch.linspace(1, 1e-5, N + 1)`), and turns it into the noise level $\sigma(t_n)$ that adaLN feeds to $f_\theta$ and $g$. The recorder can replace that grid (`record_trajectories.py --time`, AGENT_DOCUMENTATION.md §4.6). It swaps the tensor after `init_state`, keeps the same length (so still $N$ passes, the last one decoded), and leaves the sampler unmodified. The state update stays the lab's, $c_{n-1} = \hat p_n E$; the recorder refuses `--time` with `--state-update flow`, whose ratio $t_{n-1}/t_n$ reads the grid.

| `--time` | Pass $s$ ($s = 1, \dots, N$) is conditioned on | Origin |
|---|---|---|
| `lab` (default) | $t = 1 - (s-1)(1-10^{-5})/N$ | the lab's sampler (Algorithm 1) |
| `const<v>` | $t = v$ at every pass, $0 \le v \le 1$ | Pablo, 2026-11-23 (`const1`) |
| `lab<M>-const<v>` | $t = 1 - (s-1)(1-10^{-5})/M$ for $s \le M$ (the grid of an $M$-step run), then $t = v$ for $s > M$ | Pablo, 2026-11-24 (`lab180-const0`, `lab800-const0`; asked first on 2026-11-23 with $v = 1$) |
| `@file` | $t = t_s$ read from a file, one time per pass, each in $[0, 1]$: any clock | 2026-11-29, for the matched clocks of the config sweep (E3, `experiments_pablo/config_sweep/PLAN.md` §5) |

- **`const1`** conditions every pass as the first one. At $t = 1$ training showed the model either its first pass, on $z_t E$ with $\alpha_1 = 10^{-3}$ (almost pure noise), or a second pass at $t - \delta = 1 - 1/512$ on the carry of such a pass (§3, training). From pass 2 on, `const1` gives it the carry $\hat p E$ of the previous pass at $t = 1$, which is close to that second case. The time no longer tells the model how far sampling has progressed: only the carry does.
- **`lab<M>-const<v>`** runs a complete $M$-step sampling first, then keeps iterating the same map at time $v$. Its first $M$ passes are those of the $M$-step run with the same seed and batch, bit for bit (checked on 2026-11-23 for $M = 100$), except the sampled decode of pass $M$: in the $M$-step run that is the run's own final decode (global RNG stream), here a pass like any other (the recorder's private stream).
- **$t = 0$** (`lab<M>-const0`) conditions the passes after the full run on the clean end: the log-linear schedule gives $\alpha_t = 10^{-3} + (1 - 10^{-3})(1 - t)$, so $\alpha_0 = 1$ and $\sigma = -\log \alpha_0 = 0$, which is finite. It lies slightly past what training samples ($t \ge 10^{-3}$, `sampling_eps`) and past the last pass of the lab's grid ($t \approx 1/N$, $4.9 \times 10^{-4}$ for $N = 2048$).
- The recorder stores the times actually used in `metrics.npz` `t`, and the schedule in `meta.json` (`time`, `time_formula`, `time_lab_passes` $= M$, `time_value` $= v$).

## 4. Check of the diagram

[`related_work/Diffusion_Loopholing_LAW.html`](related_work/Diffusion_Loopholing_LAW.html), checked against the paper and the code on 2026-11-14.

**Correct as drawn.**

- **LAW lane.**
  - The only thing carried between steps is $c = \hat pE$ ($L \times d$), and the backbone takes $c$ directly, with no token lookup after the first pass.
  - $\hat p = \mathrm{softmax}(g(h)/T)$, and tokens are decoded once, after the last pass.
  - The prompt slots are reset to clean embeddings at every step (caption).

  This matches Algorithm 1 and `LAWSampler`.
- **Loopholing lane.** The input is $E(z_t) + \mathrm{LN}(h)$. Tokens are sampled at every step and the hidden state travels as a second path, starting from zero. This matches eq. (5) and `LDDMSampler` (`injection_mode='add'`, `latent_ln`).
- **Masked-diffusion lane.** Only tokens and masks cross the boundary between steps.
- **Geometry panel.**
  - $c$ lies in the convex hull of the token embeddings, which is the image of the simplex under $E$.
  - LAW starts at the embedding of a random token (eq. 6).
  - A lower $T$ moves the state closer to a vertex.
- **Comparison table, LAW column.** The training corruption is uniform (eq. 1), sampling starts from embeddings of random tokens, the state is $c$ alone, nothing is committed until the end, and the loss is on the last pass only (eq. 11).
- **Section 6.** The LAW paper never reads answers from intermediate states (it has no intermediate-step analysis), so early exit and temporal voting on LAW trajectories are indeed untested.

**To fix or clarify** (most important first).

1. **Time conditioning is missing in all three lanes.** Draw $f_\theta(\cdot, t)$, or add $t$ as an input to the $f_\theta$ box. For LAW it matters most, as explained in §3, item 1.
2. **Temperature symbol.** The diagram writes $\tau$; the paper and Pablo's notation write $T$.
3. **Mixed index conventions.** Lanes 1–2 step $t \to t-1$, lane 3 steps $n \to n-1$, and "$t-1$" reads as "time minus one". The paper indexes every sampler by $t_n$, $n = N, \dots, 1$. Suggest $z_{t_n} \to z_{t_{n-1}}$, or $t \to s$ with $s < t$, everywhere.
4. **The start of the LAW lane.** Its first box could say $c_N = E(z)$, $z \sim$ uniform prior (today this only appears in the geometry panel and the table). The "no lookup" box is true for every pass except the first.
5. **"Training inputs come from: the model's own states"** (table, LAW column) is only half true. With probability $p = 0.9$ there are $M = 2$ passes: the first on corrupted tokens $z_tE$ (forward corruption, as in Duo), the second on the model's own state at $t - \delta$ (stop-gradient). Otherwise there is a single pass on $z_tE$. $T$ is also randomized during training. Suggested wording: "corrupted tokens, then $M-1$ passes on its own states at decreasing $t$ (stop-grad), with random $T$".
6. **Section 5 (answer length).**
   - In TinyGSM the canvas after the program is one EOS followed by `[PAD]` tokens, not repeated EOS.
   - The lab's GSM8K pipeline doesn't cut at the first EOS. It decodes every generated slot with `skip_special_tokens=True`, which drops EOS and `[PAD]` wherever they are. The sandbox then keeps the code from the first `def` and cuts it at the first line that fails to parse.
   - In practice the visible answer still ends where the program ends.
7. **Minor.**
   - The Loopholing arrow is labelled $h_{t-1}$ while the next input box adds $\mathrm{LN}(h_t)$. That is consistent only after renaming $t-1 \to t$. The paper calls the carried quantity $c_s = \Phi^{\mathrm{Hid}}_\theta(h_t) = \mathrm{LN}(h_t)$.
   - In the toy, the masked-diffusion row commits "the most confident" position, which is confidence-based remasking (LLaDA, Dream). MDLM's ancestral sampler unmasks positions at random.
   - The toy decodes LAW with the argmax, whereas the GSM8K setting samples. Both agree at $T = 0.1$ almost always.
8. **Not checked.** The flow-LM (FLM) panel and column, because that paper isn't in `related_work/`.

**What the first recording adds** (16 problems, $T = 0.1$, 32 steps; `experiments_pablo/RESEARCH_NOTEBOOK.md` 2026-11-14 18:40). The geometry panel draws LAW moving gradually through the interior of the hull. At $T = 0.1$ that is not what happens. The first prediction $\hat p_N$ is already sharp: its mean entropy is 0.04 nats, and half of the slots already have their final top-1 token. One update therefore takes the state from the random-token vertex to near a vertex, and later steps move only a few slots. The gradual interior path may fit $T = 1$, which hasn't been measured yet.

## 5. Trajectory metrics

These are the quantities recorded for the stopping-time study (`experiments_pablo/RESEARCH_PLAN.md` O5). Pablo will plot them later (O6).

They are defined for problem $i$, pass $s = 1, \dots, N$ in sampling order ($n = N - s + 1$), and generated slot $\ell \ge P_i$; prompt slots are excluded. $p_s^\ell \in \Delta^{\lvert V\rvert}$ denotes $\hat p$ at pass $s$ and slot $\ell$, and $p^\ell_s(v)$ its value at token $v$. Logarithms are natural (nats).

**Step 0** (since 2026-11-17). The input of the first pass is a point of the simplex image too: $c_N^\ell = q_0^\ell E$, with $q_0^\ell = \delta_{z^\ell}$ (one-hot on the random token) for the lab's start and $q_0^\ell = \mathrm{softmax}(\varepsilon^\ell / T)$ for `--init gauss` (§3). The recorder treats it as a step $s = 0$ with $p_0^\ell := q_0^\ell$, so every quantity below is also defined at $s = 0$, and JS and TV at $s = 1$ compare $p_1$ with $p_0$. Step 0 is not a prediction: nothing has run yet, and it shows what the first pass starts from. For the lab's start, $p_0$ is one-hot, so $H_0 = 0$, $m_0 = 1$, the log-gap is $+\infty$, the top-2 token has probability 0 (it is stored as id −1, log-probability $-\infty$), both decodes are $z$ itself, and $d_{\mathrm{TV}}(p_1, p_0) = 1 - p_1(z)$. For `gauss`, the sampled decode draws $y_0 \sim q_0$ from its own private generator (seed $3{,}000{,}003 + $ `seed`). The step-0 values are stored apart, in `step0.npz` and `decodes_step0.jsonl` (AGENT_DOCUMENTATION.md §5.2), so the arrays of steps $1, \dots, N$ keep their layout; the dashboard shows them as the first step. Only the generated slots $\ell \ge P$ start random: the sampler writes the prompt into the slots $\ell < P$ before the first pass (`_project_prefix`, `samplers.py`) and keeps their clean embeddings $E(z^\ell)$, $z^\ell$ the prompt token, at every step (§3, lines 1 and 5), so $p_0$ is not defined there. Sudoku's clue cells and Maze's walls, start and goal are generated slots whose answer repeats the prompt, so they start random like the rest: at step 0 they hold the prompt's token only at chance level ($1/\lvert V\rvert$: $1/12$ for Sudoku, $1/6$ for Maze).

1. **Per-step correctness** (one 0/1 value per problem and pass). Decode $\hat p$ at pass $s$ as if sampling stopped there, then score the program with the lab's sandbox:

   $$a^{\mathrm{raw}}_{s} = \mathrm{correct}\big(\mathrm{detok}(y_s)\big), \quad y_s^\ell \sim p_s^\ell \qquad\qquad a^{\max}_{s} = \mathrm{correct}\big(\mathrm{detok}(y_s)\big), \quad y_s^\ell = \arg\max_v p_s^\ell(v)$$

   - At $s = N$, $y_N$ is the run's own $\eta_{\mathrm{raw}}$ decode, so $a^{\mathrm{raw}}_N$ is exactly what the GSM8K evaluation scores.
   - Intermediate samples come from a separate random stream. Decoding only reads $\hat p$; it doesn't change the trajectory.
   - The program's returned value is also stored, to compare answers across steps.
2. **Top-1 token.** $v^{(1)\ell}_s = \arg\max_v p_s^\ell(v)$, and $v^{(2)\ell}_s$ is the runner-up. Derived quantity: the **settling step** of slot $\ell$ is the smallest $s$ with $v^{(1)\ell}_{s'} = v^{(1)\ell}_N$ for every $s' \ge s$.
3. **Margin.**

   $$m_s^\ell = p_s^\ell\big(v^{(1)}\big) - p_s^\ell\big(v^{(2)}\big) \in [0, 1].$$

   The top-1 and top-2 log-probabilities are stored too. Their difference is the **log-gap** $\log p_s^\ell(v^{(1)}) - \log p_s^\ell(v^{(2)}) = \big(g^{(1)} - g^{(2)}\big)/T$, the top-1 vs top-2 logit gap that Prophet and SchED use, divided by $T$.

   **At $T = 0.1$ the margin saturates.** It equals 1.0 in float32 for 97% of (slot, step) pairs, because the log-gap is usually above 80 nats. Use the log-gap as the confidence signal at low $T$.
4. **Entropy.**

   $$H_s^\ell = -\sum_{v \in V} p_s^\ell(v) \log p_s^\ell(v) \in [0, \log\lvert V\rvert],$$

   with $\log\lvert V\rvert = 10.80$ nats.
5. **Jensen–Shannon divergence** between consecutive passes, in nats, in $[0, \log 2]$:

   $$\mathrm{JS}(p_s, p_{s-1}) = \tfrac12\,\mathrm{KL}(p_s \,\Vert\, m) + \tfrac12\,\mathrm{KL}(p_{s-1} \,\Vert\, m), \qquad m = \tfrac12 (p_s + p_{s-1}),$$

   stored as `js_prev` for $s = 2, \dots, N$ (undefined at $s = 1$ in `metrics.npz`). $\mathrm{JS}(p_1, p_0)$ against step 0 is stored as `js_step1` in `step0.npz`, and $d_{\mathrm{TV}}(p_1, p_0)$ as `tv_step1`.
6. **Total variation distance** between consecutive passes, stored as `tv_prev`:

   $$d_{\mathrm{TV}}(p_s, p_{s-1}) = \frac12 \sum_{v \in V} \big\lvert p_s(v) - p_{s-1}(v) \big\rvert \in [0, 1].$$

7. **Sudoku: scores of the decoded grid** (one value per problem, pass and decoder; Sudoku recordings only). Let $y_s$ be the decoded solution slots at pass $s$ (sampled or argmax, as in item 1), $Y_s(r, c) = y_s^{10r+c}$ the decoded grid, $X$ the puzzle's unique solution and $Z$ the puzzle, with $Z(r, c) = 0$ for a blank cell.
   - **Correctness** $a_s = \mathbb 1[\,y_s^\ell = x^\ell \text{ for all 89 slots}\,]$, the exact match that `main._sudoku_eval` scores.
   - **Wrong cells** $w_s = \#\{(r, c) : Y_s(r, c) \ne X(r, c)\} \in [0, 81]$. It needs the solution.
   - **Violations**, which need only the puzzle, so a sampler could check them while it runs:

     $$v_s = \sum_{u \in \mathcal U} \Big(9 - \big\lvert \{Y_s(r, c) : (r, c) \in u\} \cap \{1, \dots, 9\} \big\rvert\Big) + \#\{(r, c) : Z(r, c) \ne 0,\ Y_s(r, c) \ne Z(r, c)\} + \#\{\text{separator slots } \ell : y_s^\ell \ne 10\},$$

     where $\mathcal U$ is the set of the 27 rows, columns and $3 \times 3$ boxes. The first sum counts the digits missing from each unit. $v_s = 0$ exactly when $Y_s$ is a complete, valid grid that keeps every clue, and since the solution is unique, exactly when $a_s = 1$. The recorder checks this identity at every step and decoder (`violations_correct_inconsistencies` in `meta.json`).
8. **Maze: scores of the decoded grid** (one value per problem, pass and decoder; Maze recordings only). Let $y_s$ be the decoded solution slots at pass $s$ (sampled or argmax, as in item 1), $Y_s(r, c) = y_s^{20r+c}$ the decoded grid, $M$ the maze (the prompt) and $X$ the label (the maze with one shortest path marked). Let $d$ be the length in moves of a shortest path from S to G in $M$, by breadth-first search over the non-wall cells (4-neighbours). Write $u(Y)$ for $Y$ with every path cell read as open (`o` → `.`), and $O_s = \{(r, c) : Y_s(r, c) = \texttt{o}\}$ for the cells marked as path.
   - **Correctness** $a_s$ is the lab's `valid_solution`, the accuracy the paper reports (any shortest path counts; `utils.maze_solution_validity`): $u(Y_s) = M$, and the cells of $O_s$ with S and G form a shortest S → G path, i.e. $\lvert O_s\rvert = d - 1$ and S reaches G through them.
   - The lab's three other criteria are stored too: **exact match** with the label, $Y_s = X$ (its `correct`, what prior work reports); `path_correct`, every cell of the labelled path is marked; and `valid_path`, $a_s$ without the condition $u(Y_s) = M$.
   - **Wrong cells** $w_s = \#\{(r, c) : Y_s(r, c) \ne X(r, c)\} \in [0, 400]$. It needs the label, and it is not 0 for a correct grid whose path differs from the labelled one: each of the 60 mazes tested on 2026-11-17 has another shortest path.
   - **Violations**, which need only the maze, so a sampler could check them while it runs:

     $$v_s = \underbrace{\#\{(r, c) : u(Y_s)(r, c) \ne M(r, c)\}}_{\text{cells not copied}} + \underbrace{\Big\lvert\, \lvert O_s\rvert - (d - 1) \Big\rvert}_{\text{path cells too many or too few}} + \underbrace{\kappa\big(O_s \cup \{S, G\}\big) - 1}_{\text{breaks}},$$

     where $\kappa$ counts the connected components (4-neighbours) of a set of cells. The first term counts walls, the start or the goal not copied, open cells turned into something else, path cells on walls, and reserved tokens. $v_s = 0$ exactly when $a_s = 1$. If the grid copies the maze, its $d - 1$ path cells lie on open cells, and they connect S to G, then a walk from S to G through them takes at least $d$ moves (any walk in the maze does) and visits at most $d + 1$ distinct cells, so it is a shortest path that uses every marked cell. The converse is immediate. The recorder checks this identity at every step and decoder (`violations_correct_inconsistencies` in `meta.json`); a unit test also checked it against the lab's checker on 4,080 decodes of 60 real mazes, 3,600 of them random corruptions of the labels.

**Precision.** Everything is computed in float64 from the bf16 tempered logits $g(h)/T$ that the sampler actually used (§3, item 8). Arrays are stored in float32, so values below about $10^{-38}$ lose precision and values below $1.4\cdot 10^{-45}$ become 0. Entropy was checked exactly against SciPy.

JS and TV need care because $p_s^\ell$ is close to one-hot. Once the mass off the top token $a$ falls below about $10^{-16}$, $p_s(a)$ and $p_{s-1}(a)$ both round to 1.0 in float64. The naive $\tfrac12\sum_v \lvert p_s(v) - p_{s-1}(v)\rvert$ then loses the top token's term and is up to 2× too low. The naive JS gets an absolute noise floor of about $10^{-17}$. Most nonzero values here are far below $10^{-16}$, so the recorder (since 2026-11-16) uses a stable form. With $\tau = \sum_{v \ne a} p(v)$, $a = \arg\max_v p_s(v)$, $m = \tfrac12(p_s + p_{s-1})$ and $d = \frac{p_s - p_{s-1}}{p_s + p_{s-1}} = \tanh\frac{\log p_s - \log p_{s-1}}{2}$:

$$d_{\mathrm{TV}} = \tfrac12 \Big( \sum_{v \ne a} \lvert p_s(v) - p_{s-1}(v) \rvert + \Big\lvert \sum_{v \ne a} \big(p_{s-1}(v) - p_s(v)\big) \Big\rvert \Big), \qquad \mathrm{JS} = \tfrac12 \sum_v m(v)\, f\big(d(v)\big),$$

with $f(d) = (1+d)\log(1+d) + (1-d)\log(1-d)$, evaluated by its series $d^2 + d^4/6 + d^6/15 + d^8/28$ for $\lvert d\rvert < 10^{-2}$. At the top token, $m(a)$ and $d(a)$ come from the $\tau$'s by the identity $p_s(a) - p_{s-1}(a) = \tau_{s-1} - \tau_s$. Against a 600-digit mpmath reference, the worst relative error of both is $10^{-13}$, from near-uniform to saturated distributions, top-token switches and $p(v) = 0$ exactly; the naive forms were off by up to 50% (TV). The two existing recordings were rerun with this code. Every other array and every scored decode came out identical, and only `js_prev` and `tv_prev` were replaced: the median nonzero TV doubled, and values above $10^{-6}$ did not change. The only pairs left outside the bounds $\tfrac12 d_{\mathrm{TV}}^2 \le \mathrm{JS} \le \log 2 \cdot d_{\mathrm{TV}}$ are at the float32 floor of $10^{-45}$.

**Why JS and TV look alike.** Per token, with $m$ and $d$ as above, the TV term is $m\lvert d\rvert$ and the JS term is $\tfrac12 m f(d)$. So

$$\mathrm{JS}(p_s, p_{s-1}) = \sum_v \underbrace{m(v)\lvert d(v)\rvert}_{\text{TV term}} \, \varphi\big(\lvert d(v)\rvert\big), \qquad \varphi(x) = \frac{f(x)}{2x} \in [0, \log 2],$$

which rises from $\varphi(x) \approx x/2$ to $\varphi(1) = \log 2$. JS is TV reweighted by a factor that depends only on the *relative* change $\lvert d\rvert$ of the tokens carrying the change, not on their size. In LAW at $T = 0.1$–$0.3$, the mass that moves between steps sits on tail tokens whose probabilities change by large factors, because a logit change is divided by $T$: $\lvert d\rvert$ is close to 1. Then JS/TV stays within about one decade below $\log 2$, while TV spans 45 decades: $\log_{10}(\mathrm{JS}/d_{\mathrm{TV}})$ has a median of −0.56 and a 1–99% range of [−1.2, −0.2] at $T = 0.1$, and −1.2 with [−1.5, −0.5] at $T = 0.3$. The rank correlation is 0.9998 and 0.998. On a log axis the two plots look identical. This is not a bug: for stopping, they carry the same information on these runs. They would differ (JS ≈ TV²) only where probabilities change by small relative amounts, $\lvert d\rvert \ll 1$.

**Exact zeros are real.** Between consecutive steps, JS and TV are exactly 0 for 86% of (slot, step) pairs. In those cases the bf16 tempered logits are bit-identical: the rounding in §3, item 8 hides changes of less than about 0.05 in $g(h)$. On a log scale, plot these zeros separately rather than dropping them.

**Which slots.** All generated slots are stored, including the tail after the program (EOS, then `[PAD]`), which the model predicts too. For per-program statistics, restrict to the slots before the first EOS of the final decode. For Sudoku, restrict to the **blank cells** ($Z(r, c) = 0$, 51 per hard puzzle): the 30 clue cells and the 8 separators are copied from the prompt. For Maze, restrict to the **open cells** ($M(r, c) = $ `.`, about 250 per maze), where the model chooses path or open; the walls, S and G are copied from the prompt. The cells the final decode marks as path (70–89 per solved maze) are a narrower choice.

**Plots.** The dashboard in `dashboard/` (AGENT_DOCUMENTATION.md §5.3) plots all of these, per experiment and across experiments:

- per-step accuracy $a_s$ (both decoders), per problem and averaged;
- top-1 changes, settled slots and settling steps;
- the per-step distribution of every metric, and one trajectory per problem;
- step × slot maps of every metric for one problem, the decoded text at any step, and one slot in detail.

It computes two of the quantities above from the stored arrays: the log-gap and the settling step. The settling step, the token changes and the content/tail split are computed for the decoded tokens $y_s$ of the decoder chosen on the page ($\eta_{\mathrm{raw}}$ by default, or argmax), so they agree with that decoder's correctness. It also restricts statistics to a slot region: by default the **content** slots before the first EOS of the final decode, as recommended above; for Sudoku, the **blank cells** (regions: blank cells, clue cells, all); for Maze, the **open cells** (regions: open cells, the path cells of the chosen decoder's final decode, walls with start and goal, all).

### Signals for settled and wrong detection

The first recordings for settled and wrong detection add the entropy of $\mathrm{softmax}(g(h))$ in nats at every generated slot and pass, as `metrics.npz` `entropy_untempered`. It uses the full LM-head logits before division by $T$. At tied maxima of the scaled logits, the study's argmax is the lowest token ID. [Study](experiments_pablo/settled_wrong_detection/AGENTS.md)

The study uses all generated slots $\ell \ge P_i$. A change of the answer at pass $s$ is any difference between the vectors of argmax tokens at $s$ and $s-1$, including the comparison with $z$ at pass 1. Its entropy over the last eight passes is the Shannon entropy in nats of the frequencies of those vectors within that window. $W$ is failure of the argmax decode at $s$ and $F$ is failure of the argmax decode at $N$.

### Stopping rules and settling

Simulated offline on the recordings (since 2026-11-18): the dashboard's "Settle detection" group (AGENT_DOCUMENTATION.md §5.3; "Stopping rules" until 2026-11-24) and `scripts/stopping_rules.py` (§5.5). Stopping after pass $s$ leaves passes $1, \dots, s$ unchanged, so the simulation is exact: the answer is the decode $y_s$ of $p_s$ (the decoder of item 1), scored as recorded, at a cost of $s$ NFE.

- **Signal.** For problem $i$, a metric $u^\ell_s$ of items 2–6 (with $-\log p_s^\ell(v^{(1)})$ and $-\log p_s^\ell(v^{(2)})$ for the surprisals) reduced over the slots $R_{i,s}$ of a region. Either the worst slot, $x_i(s) = \max_{\ell \in R_{i,s}} u^\ell_s$ for a metric whose low values mean a settled slot (entropy, JS, TV, top-1 surprisal) and $\min_{\ell}$ for a high one (margin, log-gap, top-2 surprisal), or the mean over $R_{i,s}$. Token changes give one more signal, the share $x_i(s) = \tfrac{1}{\lvert R_{i,s}\rvert}\,\#\{\ell \in R_{i,s} : y^\ell_s \ne y^\ell_{s-1}\}$, which is low when settled. A region defined by a decode (GSM8K's program, before the first EOS; Maze's path cells) is taken from $y_s$, not from $y_N$, so $x_i(s)$ is known at pass $s$.
- **Rule.** Stop problem $i$ after pass $\sigma_i = \min\{s \ge 1 : x_i(s) \le \tau(s)\}$ (low metric) or $\min\{s \ge 1 : x_i(s) \ge \tau(s)\}$ (high metric), and $\sigma_i = N$ if there is none. Its cost is the mean NFE, $\tfrac1P\sum_i \sigma_i$, and its accuracy $\tfrac1P \sum_i a_i(\sigma_i)$.
- **Threshold.** Constant, $\tau(s) = \tau(1)$, or relaxing by $b$ decades from pass 1 to pass $N$:

  $$\tau(s) = \tau(1)\cdot 10^{\pm b\,\varphi(s)}, \qquad \varphi(s) = \frac{s-1}{N-1} \ \text{(linear in } s\text{)} \quad\text{or}\quad \varphi(s) = \frac{\ln s}{\ln N} \ \text{(linear in } \log s\text{)},$$

  with $+$ for a low metric and $-$ for a high one, so $b > 0$ always makes stopping easier as $s$ grows (a SchED-style schedule) and $b < 0$ harder. In log space a rule is one comparison: $q_i(s) = d \log_{10} x_i(s) - b\,\varphi(s) \le \theta$, with $d = +1$ (low) or $-1$ (high) and $\theta = d\log_{10}\tau(1)$, so every $\tau(1)$ is swept exactly.
- **Settling** (since 2026-11-24, Pablo's request). With $a_i(s)$ the correctness of problem $i$'s decode at pass $s$ (item 1, the chosen decoder), the problem settles at

  $$s^\star_i = \min\{\, s \ge 1 : a_i(s') = a_i(N) \text{ for every } s' \in \{s, \dots, N\} \,\}.$$

  A stop $\sigma_i$ is **settled** when $\sigma_i \ge s^\star_i$, and **early** otherwise. A settled stop has the correctness of the full run and keeps it at every later pass up to $N$. An early stop may happen to have it too, so a rule can keep the accuracy and still stop early: two problems with $a(s) = 0, 1, 0, 1, \dots$ and $1, 0, 1, 0, \dots$ keep it at $\sigma = 1$, and neither has settled there. Settling follows the correctness, not the decoded answer, and is judged within the $N$ passes recorded.
- **All-settled threshold:** the $\tau(1)$ with the fewest mean NFE that stops every problem settled, $\sigma_i \ge s^\star_i$ for all $i$; ties go to the most conservative. $\sigma_i$ does not increase with $\tau(1)$ (in its relaxing direction), so the share of settled stops does not grow with it: the all-settled threshold is the last one before the first early stop, and never stopping ($\sigma_i = N$) always qualifies. **Oracle:** $\sigma_i = s^\star_i$ for every problem, at mean NFE $\tfrac1P\sum_i s^\star_i$, the fewest of any choice of stops with every problem settled. **Fixed budget:** $\sigma_i = s$ for all $i$, which stops the share $\tfrac1P\,\#\{i : s^\star_i \le s\}$ settled, every problem from $s = \max_i s^\star_i$ on.
- **Until 2026-11-24** the rules were judged by the accuracy they kept instead: the **no-loss threshold** was the $\tau(1)$ with the fewest mean NFE whose accuracy $\tfrac1P \sum_i a_i(\sigma_i)$ is at least the full run's, its oracle stopped the problems needed at their first correct pass, and its fixed budget was the smallest $s$ that keeps the accuracy. `experiments_pablo/learned_detection/old/settle_detection/settle.py` still computes it (`criterion='accuracy'`) to compare the two.

### Probes of the training distribution

Since 2026-11-29, for the config sweep (`experiments_pablo/config_sweep/PLAN.md`, whose §1–§4 give the reasoning). The recorder can run extra passes of $f_\theta$ between two passes of the sampler (`--probe-train`, `--probe-time`; code in `scripts/probes.py`, arrays in AGENT_DOCUMENTATION.md §5.2). They run through the lab's `forward_law` with the sampler's numerics (bf16 logits divided by $T$ in bf16, metrics in float64 from them) and never change the sampler's trajectory. Pass $k+1$ ($k = 0, \dots, N-1$) runs at $\tau_k$ on the state $c_k$ ($c_0 = E(z)$), so $\tau_k$ is $t$ of pass $s = k + 1$ in the notation above. They need the token-level answer $x$, so they exist for Sudoku (the unique solution) and Maze (the labelled solution) only.

- **Training's corruption.** The lab's `UniformState.q_xt` with the log-linear schedule ($\varepsilon = 10^{-3}$): at every generated slot, $z_t^\ell = x^\ell$ with probability $\alpha_t = \varepsilon + (1-\varepsilon)(1-t)$, otherwise a token drawn uniformly from all of $V$; the prompt stays clean. Its expected share of correct slots is $b(t) = 1 - (1-\varepsilon)(1 - 1/\lvert V\rvert)\,t$. **Draw $r$** ($r = 1, 2, \dots$) of a problem fixes $u^\ell \sim U(0,1)$ and $v^\ell \sim \mathrm{Uniform}(V)$ once per slot, from `numpy.random.default_rng([20261129, task code, seed, dataset index, r])` (task codes: GSM8K 0, Sudoku 1, Maze 2; all $u$ first, then all $v$), and sets $z_t^\ell = v^\ell$ if $u^\ell < (1-\varepsilon)\,t$ and $x^\ell$ otherwise. So each draw is a monotone path in $t$, runs that differ only in $N$ or $T$ share their draws, and the sampling seed changes them.
- **E1, training's first pass at the sampler's time** (`--probe-train D`). At the probed passes (every $k \le 8$, every $(N/32)$-th pass and the last), $D$ draws $\hat p^{\,\mathrm{tr},r}_{\tau_k} = \mathrm{softmax}\big(g(f_\theta(E(z^{(r)}_{\tau_k}), \tau_k))/T\big)$, with no carry, at the sampler's own $\sigma(\tau_k)$ (which equals `_pass_schedule`'s for a one-pass update at $t = \tau_k$) and at the sampler's $T$. Between two outputs $a$, $b$ of the same pass, problem and slot it stores four distances:
  - $d_{\mathrm{JS}} = \sqrt{\mathrm{JS}(\hat p^{a}, \hat p^{b})}$ (JS in nats) and $d_{\mathrm{TV}} = \mathrm{TV}(\hat p^{a}, \hat p^{b})$, in the stable forms above, in float32;
  - $d_c = \lVert \hat p^{a}E - \hat p^{b}E \rVert_2 / D_E$, with $D_E = \big(\mathbb E_{u \ne v}\lVert E_u - E_v\rVert_2^2\big)^{1/2}$ over the ordered pairs of distinct tokens, so that 1 means about one token apart ($D_E = 1.399$ for `sudoku-hard`);
  - $d_h = \big\lVert h^{a}/\lVert h^{a}\rVert_2 - h^{b}/\lVert h^{b}\rVert_2\big\rVert_2 \in [0, 2]$, with $h$ the LM head's input.

  The pairs are each sampler replica with each training draw (cross), the training draws among themselves, and the replicas among themselves. The training outputs also get their top-1/top-2 tokens and log-probabilities, their entropy at $T$ and at $T_c = 1/\rho$ and $\rho$ (training's range of state temperatures), and their **softness** $\lVert \hat pE - E_{v^{(1)}}\rVert_2 / D_E$, 0 for a token embedding; the sampler's outputs get their softness.
- **E2, the response to $t$** (`--probe-time`). Fixed inputs $u$, each given at every $t' \in \{1, 0.9, \dots, 0.1, 0.03, 0.001\}$ and at its own time, one pass $f_\theta(u, t')$ each, at the run's $T$:
  - tokens $Z(s) = E(z_s)$, draw 1, $s \in \{1, 0.8, 0.6, 0.4, 0.2, 0.1, 0.03, 0\}$, own time $s$ (0.001, training's smallest $t$, for $Z(0) = E(x)$);
  - training states $C^{\mathrm{tr}}(s) = \mathrm{softmax}\big(g(f_\theta(E(z_s), s_b))/T\big)E$ (the lab's `_build_carry`), with $s_b = \max(s, \delta + 0.001(1-\delta))$, own time $s_b - \delta$: training's looped input. For $s = 0$ the first pass runs on $E(x)$ at $s_b = \delta + 0.001(1-\delta)$, training's smallest first-pass time of a two-pass update;
  - the sampler's states $C(k) = c_k$ and the same as tokens, $H(k) = E(\arg\max \hat p_k)$, for $k \in \{1, 2, 3, 5, 10, N/4, N/2, N-1\}$, own time $\tau_k$.

  Per input, $t'$, problem and slot it stores the output's top-1 token and entropy, and how far the pass moved the input: $\mathrm{JS}(\hat p'^{\,\ell}, q^\ell)$, with $q$ the input's weights (one-hot for tokens, $\hat p$ for soft states), and $\lVert \hat p'^{\,\ell}E - u^\ell\rVert_2 / D_E$. Keep (the share of the input's correct slots still correct), repair (the share of its wrong slots made right) and the best $t'$ are read from these afterwards (`experiments_pablo/config_sweep/`).

## 6. What the recorder stores, and why not the full $\hat p$

The first run had 16 problems at 32 steps: 7112 generated slots (prompts are 29–113 tokens long) and $\lvert V\rvert = 49153$.

| Storing | Size |
|---|---|
| Every $\hat p$ vector of the generated slots, fp32 | 44.7 GB |
| Every logit vector $g(h)$, bf16 (lossless: the model computes them in bf16) | 22.4 GB |
| The same for all 1319 GSM8K problems at 32 steps | 1.8 TB (bf16 logits) to 3.7 TB (fp32), ×32 at 1024 NFE |
| What the recorder stores: all metrics above, top-16 tokens of $\hat p$, every per-step decode | **6 MB** (compressed `.npz`; AGENT_DOCUMENTATION.md §5.2) |

**Decision:** compute the metrics during the run and store them, plus the top-16 of $\hat p$. Do not store the full vectors. The reasons:

1. Every requested quantity reduces each slot's distribution, or pair of distributions, to a number. It can be computed exactly during the run, in float64 on the GPU, for about 1/3700 of the storage.
2. Rerunning is cheap and exact. The 16 problems at 32 steps take about 75 s. The trajectory is reproducible: the recorder's final responses were identical, 16 out of 16, to the lab's own evaluation with the same seed and batch size. A new metric means adding it to the recorder and rerunning, not keeping 22 GB on disk in case.
3. It scales to the full test set and to more steps. The full vectors don't.
4. The top-16 tokens keep part of the flexibility the full vectors would give, for example runner-up tokens and approximate distances between any two steps.

**Sudoku and Maze are the exceptions.** With $\lvert V\rvert = 12$ and $6$, the top-K arrays ($K = \lvert V\rvert$) are the full $\hat p$ of every slot and step, sorted: 3 MB for 16 Sudoku puzzles at 100 steps, 19 MB for 16 mazes at 256 steps. Any other function of $\hat p$ can be computed from `topk.npz` without rerunning.

If the full $\hat p$ of a few problems is ever needed, it costs about 1.4 GB per problem at 32 steps. A dump option could be added to the recorder.
