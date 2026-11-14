# Notation, LAW sampling and trajectory metrics

This file is the shared vocabulary for writing about LAW. It covers Pablo's notation and its equivalents in the paper (arXiv 2610.30068, [`related_work/2610.30068.pdf`](../related_work/2610.30068.pdf)) and in the lab's code (`github/law/`). It also gives the sampling procedure, checked against both, and defines the per-step quantities recorded for the stopping-time study. **Last checked: 2026-11-14**, against the paper (v3) and `github/law` at `3055c55`.

## Index

1. [How to use this file](#1-how-to-use-this-file)
2. [Symbols: Pablo, paper, code](#2-symbols-pablo-paper-code)
3. [LAW sampling, step by step](#3-law-sampling-step-by-step)
4. [Check of the diagram `related_work/Diffusion_Loopholing_LAW.html`](#4-check-of-the-diagram)
5. [Trajectory metrics (what `raw_data/` holds)](#5-trajectory-metrics)
6. [What the recorder stores, and why not the full $\hat p$](#6-what-the-recorder-stores-and-why-not-the-full-p)

## 1. How to use this file

- Write math about LAW in Pablo's notation, in LaTeX (`$...$` inline, `$$...$$` for display). When the paper or the code uses a different symbol, look it up in §2.
- §5 defines every quantity stored in `raw_data/`. AGENT_DOCUMENTATION.md §5.2 gives the array names and shapes. To change a definition, edit §5 first, then `scripts/record_trajectories.py`, and log the change in RESEARCH_NOTEBOOK.md.
- Edit in place. Keep the "Last checked" line current when you re-check against a new paper version or lab commit.

## 2. Symbols: Pablo, paper, code

The sequence has $L = 512$ slots: the prompt fills slots $\ell < P$, and the model generates slots $\ell \ge P$. $V$ is the vocabulary, with $|V| = 49153$ (SmolLM's 49152 tokens plus the `[PAD]` token the lab adds; EOS is id 0, `[PAD]` is id 49152). The embedding dimension is $d = 768$. $N$ is the number of sampling steps (= NFE), and $n = N, \dots, 1$ counts them down.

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
6. **Decoder.** GSM8K uses $\eta_{\mathrm{raw}}$ (sampling; `noise_removal=ancestral`), as in the paper. The code samples with the Gumbel-max trick on bf16 probabilities.
7. **Settings of this checkpoint that change the formulas:**
   - `model.embed_norm=false`, so $c = \hat p E$ exactly. With `embed_norm=true`, `_build_carry` would also project $c$ onto a sphere.
   - `model.mode_embedding=False` (the paper uses a mode embedding only on OWT). Otherwise $f_\theta$ would also receive a "first pass vs. looped" flag.
   - Sampling uses the EMA weights.
8. **Numerics.**
   - The backbone runs under bf16 autocast (`DIT.forward`), so the logits $g(h)$ are bf16.
   - The sampler divides them by $T$ in bf16 too (`apply_temperature`). bf16 keeps 8 significant bits, so at $T = 0.1$ the tempered logits are coarsely rounded: a value near 200 is rounded to the nearest integer. Measured in the first recording (2026-11-14): the top-1 vs top-2 gap of $g(h)/T$ has a median of 184, and 93% of these gaps are whole numbers.
   - $\hat p$ for the state is then a softmax rounded to bf16 and cast to fp32 before the product with $E$.
   - The recorder computes its metrics in float64 from exactly these bf16 tempered logits.

Training, for reference (not part of sampling): this checkpoint is Duo fine-tuned with LAW for 50k steps at batch 512. Each update draws $M = 2$ passes with probability $0.9$, otherwise $M = 1$. The first pass sees corrupted tokens $z_t E$, and the second sees $\mathrm{sg}[\Phi^{\mathrm{E.E.}}_\theta(f_\theta(z_tE, t); T)]$ at time $t - \delta$, with $\delta = 1/512$. The NELBO loss is applied to the last pass only. The state's temperature is drawn at random with $\rho = 3$ (eq. 12). Training also covers the padding (`data.train_on_pad=True`), so the model is trained to predict the whole canvas after the prompt: the program, one EOS, then `[PAD]`.

## 4. Check of the diagram

[`related_work/Diffusion_Loopholing_LAW.html`](../related_work/Diffusion_Loopholing_LAW.html), checked against the paper and the code on 2026-11-14.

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

**What the first recording adds** (16 problems, $T = 0.1$, 32 steps; RESEARCH_NOTEBOOK.md 2026-11-14 18:40). The geometry panel draws LAW moving gradually through the interior of the hull. At $T = 0.1$ that is not what happens. The first prediction $\hat p_N$ is already sharp: its mean entropy is 0.04 nats, and half of the slots already have their final top-1 token. One update therefore takes the state from the random-token vertex to near a vertex, and later steps move only a few slots. The gradual interior path may fit $T = 1$, which hasn't been measured yet.

## 5. Trajectory metrics

These are the quantities recorded for the stopping-time study (RESEARCH_PLAN.md O5). Pablo will plot them later (O6).

They are defined for problem $i$, pass $s = 1, \dots, N$ in sampling order ($n = N - s + 1$), and generated slot $\ell \ge P_i$; prompt slots are excluded. $p_s^\ell \in \Delta^{\lvert V\rvert}$ denotes $\hat p$ at pass $s$ and slot $\ell$, and $p^\ell_s(v)$ its value at token $v$. Logarithms are natural (nats).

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

   stored as `js_prev` for $s = 2, \dots, N$ (undefined at $s = 1$).
6. **Total variation distance** between consecutive passes, stored as `tv_prev`:

   $$d_{\mathrm{TV}}(p_s, p_{s-1}) = \frac12 \sum_{v \in V} \big\lvert p_s(v) - p_{s-1}(v) \big\rvert \in [0, 1].$$

**Precision.** Everything is computed in float64 from the bf16 tempered logits $g(h)/T$ that the sampler actually used (§3, item 8). Arrays are stored in float32, so values below about $10^{-38}$ lose precision. The implementation was checked against SciPy float64 references: JS to a relative error of $2\cdot 10^{-5}$ for values down to $10^{-12}$, TV to $10^{-15}$, and entropy exactly.

**Exact zeros are real.** Between consecutive steps, JS and TV are exactly 0 for 86% of (slot, step) pairs. In those cases the bf16 tempered logits are bit-identical: the rounding in §3, item 8 hides changes of less than about 0.05 in $g(h)$. On a log scale, plot these zeros separately rather than dropping them.

**Which slots.** All generated slots are stored, including the tail after the program (EOS, then `[PAD]`), which the model predicts too. For per-program statistics, restrict to the slots before the first EOS of the final decode.

**Plots.** The dashboard in `experiments_pablo/dashboard/` (AGENT_DOCUMENTATION.md §5.3) plots all of these, per experiment and across experiments:

- per-step accuracy $a_s$ (both decoders), per problem and averaged;
- top-1 changes, settled slots and settling steps;
- the per-step distribution of every metric, and one trajectory per problem;
- step × slot maps of every metric for one problem, the decoded text at any step, and one slot in detail.

It computes two of the quantities above from the stored arrays: the log-gap and the settling step. It also restricts statistics to a slot region: by default the **content** slots before the first EOS of the final decode, as recommended above.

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

If the full $\hat p$ of a few problems is ever needed, it costs about 1.4 GB per problem at 32 steps. A dump option could be added to the recorder.
