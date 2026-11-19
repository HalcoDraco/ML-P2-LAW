# Research plan: Pablo, LAW project

The current state of my research: goal, status, objectives, hypotheses, next steps and the numbers to compare against. **Last updated: 2026-11-19.**

## Index

1. [How to use this file](#1-how-to-use-this-file)
2. [Goal and scope](#2-goal-and-scope)
3. [Current status](#3-current-status)
4. [Objectives](#4-objectives)
5. [Hypotheses](#5-hypotheses)
6. [Open questions](#6-open-questions)
7. [Next steps](#7-next-steps)
8. [Reference numbers (paper vs. ours)](#8-reference-numbers)
9. [Constraints and resources](#9-constraints-and-resources)

## 1. How to use this file

- This is a **living document**: edit sections in place so they always describe *now*, and bump "Last updated". The history of how we got here goes in [RESEARCH_NOTEBOOK.md](RESEARCH_NOTEBOOK.md) (append-only). Procedures go in the repo's [AGENT_DOCUMENTATION.md](../AGENT_DOCUMENTATION.md).
- **Paths are relative to the repo root**, where the shared setup lives since 2026-11-19: `models.toml`, `scripts/`, `runs/`, `raw_data/`, `dashboard/` (before, they were in this folder).
- **Objectives** (§4) and **hypotheses** (§5) have stable IDs (O1, H1, …). Never reuse an ID. Set the status to *done* or *dropped* (objectives), or *supported*, *refuted* or *inconclusive* (hypotheses), and give the evidence: run folder plus notebook date.
- Items marked *(proposed)* are the agent's suggestions, not agreed with Pablo or the lab yet. Pablo confirms or deletes them.
- Keep it short. If a section grows past a screen, move details to the notebook and link them.

## 2. Goal and scope

- **Project:** research with the lab on LAW, *Loopholing All the Way: Language Modeling with pure Self-Conditioning* ([arXiv 2610.30068](https://arxiv.org/abs/2610.30068); code in `github/law/`, checkpoints in `hf/law/`). LAW is a continuous generative model built purely on self-conditioning. Each sampling step feeds the next one the *expected embedding* under the denoiser's prediction, and tokens are decoded once, at the end.
- **Main objective of the project** (shared with the team, [../AGENTS.md](../AGENTS.md#research-objective)): **find out when to stop reasoning in LAW.** LAW refines its state for a fixed $N$ steps and decodes once at the end. The question is when the refinement can stop without losing accuracy, judged from signals visible during sampling. Ideas to borrow come from `related_work/`: Prophet's top-1 vs top-2 gap, SchED's progress-dependent threshold, and the temporal stability of answers from *Time Is a Feature*.
- **My experiments:** run locally on an RTX 2060 (6 GB), with the team's shared setup at the repo root (in this folder until 2026-11-19), on the smallest task with released checkpoints: **TinyGSM → GSM8K accuracy**. Since 2026-11-16, also **hard Sudoku** (exact match): the lab released its main Sudoku checkpoints separately, in `aerdna/LAW-cs433`. Since 2026-11-17, also **Maze-Hard 20×20** (valid shortest path), from the same repo. OWT has checkpoints but is scored by perplexity and is much more expensive.
- **Approach:** record what the model predicts at every step (`raw_data/`, AGENT_DOCUMENTATION.md §4.6), plot it, then derive and test stopping rules. Notation and metric definitions: [NOTATION.md](../NOTATION.md).

## 3. Current status

*As of 2026-11-19 18:30.*

- ✅ **Shared setup at the repo root; experiment menu grouped by task** (2026-11-19, Pablo's request; tooling, no new results). The dashboard, the scripts, `models.toml`, the venv, checkpoints, data cache, recordings and evaluation runs moved from `experiments_pablo/` to the repo root, with AGENT_DOCUMENTATION.md and NOTATION.md, so the whole team can use them; this folder keeps my plan and notebook. Experiment ids are unchanged, so bookmarked dashboard links still work. The dashboard's experiment menu now groups the runs by task, ordered by model and settings, with each variant under the run it pairs with (AGENT_DOCUMENTATION.md §5.3, "Finding an experiment"). Notebook 2026-11-19.
- ✅ **Threshold stopping rules, simulated on the existing recordings** (O7, 2026-11-18, Pablo's request; no new runs). A rule stops each problem at the first pass where one signal (a metric over the region's worst slot or its mean, or the share of changed tokens) crosses a threshold, constant or relaxing with progress, and keeps the decode there. The thresholds are set per experiment.
  - **A constant threshold works.** It keeps the full run's accuracy at 5–21 mean NFE (5–27% of $N$) on every lab-sampler recording, where a fixed budget needs 7–114 and the oracle 3–8 (H5). Examples: Sudoku 128 × 256, 10.2 NFE, against 88 for a fixed budget; Maze (argmax), 16.9 against 113; GSM8K 32 × 64 at T=0.1, 6.6 against 18. Cross-validated, it loses 0–2 problems.
  - **A relaxing threshold** only gives up on the problems that never settle, as a step cap would (H11). It halves the NFE of the Sudoku-128 runs, also cross-validated, but brings little elsewhere.
  - **Maze must decode the argmax at the stop.**
  - Tools: the dashboard's new "Stopping rules" group, which sweeps every threshold (BUILD_VERSION 7), and `scripts/stopping_rules.py` (cross-validation; AGENT_DOCUMENTATION.md §5.3, §5.5; NOTATION.md §5, "Stopping rules"). Notebook 2026-11-18 14:55 and 15:00.
- ✅ **Step 0 is recorded and shown** (2026-11-17, Pablo's request). Every recording now also holds step 0, the first pass's input as weights $q_0$ (one-hot on $z$, or the `gauss` mixture), recorded like a step (NOTATION.md §5, "Step 0"; files `step0.npz`, `decodes_step0.jsonl`). The dashboard starts every plot at $s = 0$ (BUILD_VERSION 5). All 15 existing recordings got it from `scripts/add_step0.py`, whose reruns reproduced every file of steps 1..N byte for byte. Step 0 is correct for no problem; at step 1 the sampled tokens change in every GSM8K generated slot and in 84–92% of the Sudoku and Maze slots (notebook 15:50). Only the generated slots start random; the prompt is clean at every step. The dashboard can also show the prompt (slot option "Whole sequence") and marks each slot's type (prompt, generated content, generated copy of the prompt, tail) with a thin strip (BUILD_VERSION 6, notebook 23:30).
- ✅ **Maze is a third task** (2026-11-17). The lab released four Maze-Hard 20×20 checkpoints in `hf/LAW-cs433/maze/` (the submodule bump to `acdfd24` was committed with the Maze work, `400640a`). Models: `maze-hard` (the paper's main configuration, $\rho = 2$, seed 1), `maze-hard-seed2`, `maze-hard-seed3` and `maze-hard-noreg` (sha256 and pickle audit OK). The lab's 1,000 validation mazes were generated locally and match the ground truths of its released results (1000/1000). Correct = a valid shortest path with the maze copied, the paper's metric; the recorder also keeps exact match with the labelled path, the wrong cells and a violation count that needs no label (0 exactly when correct; NOTATION.md §5, item 8). The dashboard shows the decoded maze at every step (AGENT_DOCUMENTATION.md §4.7, §5.3).
- ✅ **First Maze recording:** `maze-hard`, 16 mazes × 256 NFE, T=1: **15/16** valid solutions, all 15 with the labelled path. The lab's evaluation gives identical final grids (16/16). One pass already solves 8/16 (η_raw). Folder: `raw_data/maze-hard/steps256_T1_n16_bs16_seed1_20261117-131851/` (notebook 13:20 and 13:30; H10).
- ✅ **Models are first-class** (2026-11-16). Every run is a model of `models.toml`: a lab script plus a released checkpoint (`gsm8k-ft50k`, `gsm8k-ft15k`, `gsm8k-scratch`, `sudoku-hard` and seeds 2–3). Every script takes the model's name, and outputs go to `runs/<model>/` and `raw_data/<model>/`. The lab's Hugging Face repos are submodules `hf/<name>`: `hf/law` and, since today, `hf/LAW-cs433` (hard Sudoku). New checkpoints are added as described in AGENT_DOCUMENTATION.md §4.7.
- ✅ **Hard Sudoku is a second task** (2026-11-16). The model is `sudoku-hard`, seed 1 of the paper's main Sudoku configuration (sha256 and pickle audit OK). The lab's 2,000 validation puzzles were generated locally and checked. The recorder and the dashboard handle Sudoku: grid view, wrong cells, violations (AGENT_DOCUMENTATION.md §4.7).
- ✅ **Sudoku recordings:** 16 puzzles at 100 NFE, T=0.3 (Pablo's fallback, since the paper reports only 180 NFE at T=1): 15/16. Then **128 puzzles at 256 NFE, T=1: 122/128 = 95.3%** (paper 96.5% at 180 NFE; seed-1 README 95.7%). Both have final grids identical to the lab's evaluation (16/16 and 128/128). Folders: `raw_data/sudoku-hard/steps100_T0.3_n16_bs64_seed1_20261116-154742/` and `raw_data/sudoku-hard/steps256_T1_n128_bs64_seed1_20261116-164937/` (notebook 15:48 and 17:00; H7).
- ✅ **Sudoku with seed 2** (another random input; the same 16 puzzles, 100 NFE, T=0.3): **14/16** (seed 1: 15/16). The lab's evaluation gives identical grids. Folder: `raw_data/sudoku-hard/steps100_T0.3_n16_bs64_seed2_20261116-190548/` (notebook 19:06).
- ✅ **Flow-matching state update** (O9, Pablo's variant; NOTATION.md §3): $c_s = \tfrac st c_t + (1-\tfrac st)\,\hat p E$ instead of $c_s = \hat p E$, recorded with `--state-update flow` at the four existing settings, with the same problems and the same initial $z$. **It is worse everywhere**: GSM8K T=0.1 2/16 (law 8/16), GSM8K T=0.3 9/32 (law 18/32), Sudoku T=0.3 8/16 (law 15/16), Sudoku T=1 84/128 = 65.6% (law 95.3%). Its answers arrive only near the last step and oscillate (notebook 19:00 and 19:10; H8). Folders: `raw_data/<model>/*_seed1_flow_20261116-*`.
- ✅ **GSM8K at T=0.1, 32 problems × 64 NFE** with the lab's sampler (the baseline missing at this size; T=0.3 existed): **16/32 = 50.0%** (paper 50.7% at 64 NFE, T=0.1). Folder: `raw_data/gsm8k-ft50k/steps64_T0.1_n32_bs4_seed1_20261116-213135/` (notebook 21:56).
- ✅ **Random-mixture initial state** (O9, Pablo's variant; NOTATION.md §3): $c_N = \mathrm{softmax}(\varepsilon/T)\,E$ with $\varepsilon \sim \mathcal N(0, I)$ instead of $E(z)$ (`--init gauss`), with both updates, same problems and seed. **With the lab's update it changes little**: GSM8K T=0.1 18/32 (random tokens 16/32), Sudoku T=1 117/128 = 91.4% (95.3%); neither difference is significant. **`flow` stays worse from it**: GSM8K 10/32, Sudoku 89/128 = 69.5% (from random tokens 84/128), although on Sudoku it converges sooner (notebook 21:56 and 21:58; H8, H9). Folders: `raw_data/<model>/*_seed1_gaussinit*_20261116-21*`.

- ✅ Local environment (Python 3.12, torch 2.7.0, lab pins) and pipeline work on the RTX 2060. Two local patches were needed, both outside the lab code: a flash-attn stand-in and CPU checkpoint loading (AGENT_DOCUMENTATION.md §7).
- ✅ Downloaded and verified (sha256) the main fine-tuned checkpoint: `tinygsm/finetune/law/finetune_tinygsm_law_ee_replace_p10_p90_elbo_last_only_temperature_rng_3_bs_512/2-50000.ckpt`.
- ✅ Notation fixed and checked against the paper and the code. Pablo's 7-step sampling description is correct; its one omission is the time conditioning, $h = f_\theta(c_n, t_n)$. The diagram in `related_work/` is right on mechanics but needs a few fixes (NOTATION.md §3–4).
- ✅ **First trajectory recording** (O5): 16 problems, 32 NFE, T=0.1. Folder: `raw_data/gsm8k-ft50k/steps32_T0.1_n16_bs4_seed1_20261114-182823/`.
- ✅ **Second trajectory recording** (O5): 32 problems, 64 NFE, T=0.3; 18/32 at the last step. Folder: `raw_data/gsm8k-ft50k/steps64_T0.3_n32_bs4_seed1_20261114-220954/` (notebook 22:14).
  - Final accuracy is **8/16** (paper: 46.6% at this setting).
  - The final responses are identical (16/16) to the lab's own evaluation with the same seed and batch size.
  - First observations: every problem that ends correct is already correct by step 2–7 of 32 and stays correct. Top-1 tokens stop changing by about step 15 (notebook 18:40).
- ✅ **Trajectory dashboard** (O6 tooling): `dashboard/index.html` plots every recording in `raw_data/`. It shows accuracy per step, correctness per problem, top-1 changes and settling, the per-step distribution and per-problem trajectories of every metric, a problem explorer down to single slots, and comparisons across experiments. Its data are built by `scripts/build_dashboard.py` and match numpy recomputations from the raw arrays (AGENT_DOCUMENTATION.md §5.3).
- ⏹ The full GSM8K run (1319 problems, 64 steps, T=1) was **stopped on request** after 62/165 batches. It produced no accuracy, because the lab code only writes and scores samples after the last batch. Folder: `runs/gsm8k-ft50k/steps64_T1.0_nall_20261114-154223/` (logs only). Paper reference for that setting: **39.9%**.
- Measured GSM8K accuracies so far are on 16- and 32-problem subsets; Sudoku on up to 128 puzzles; Maze on 16 mazes (§8).

## 4. Objectives

| ID | Objective | Status |
|---|---|---|
| O1 | Run LAW inference locally and get the final GSM8K accuracy of a released checkpoint | partly done: accuracies on 16-problem subsets (8 NFE T=1: 2/16; 32 NFE T=0.1: 8/16). No full-set accuracy yet (the 64-NFE run was stopped). |
| O2 | Reproduce one paper number locally, within statistical noise: fine-tuned LAW, 64 NFE, T=1 → 39.9% (Table 10) | open: needs a finished run (full set, or a subset with a wider CI). The 32 NFE, T=0.1 subset (8/16, CI [25, 75]) is consistent with 46.6% but far too small to count. |
| O3 | *(proposed)* Make local evaluation fast enough for NFE sweeps up to 1024: about 24 h per 1024-NFE run today | open |
| O4 | *(proposed)* Reproduce the from-scratch LAW result and the low-NFE trends of Table 10 (T=0.1; the 15k- vs 50k-step fine-tuning checkpoints) | open |
| O5 | Record, at every sampling step, what LAW predicts: per-step decode correctness, top-1 token, top-1 vs top-2 margin, entropy, JS and TV between steps (definitions: NOTATION.md §5). Pilot: 16 problems, fine-tuned 50k checkpoint, T=0.1, 32 NFE. | done for the pilot (2026-11-14 18:33). Recorder: `scripts/record_trajectories.py`; data: `raw_data/.../steps32_T0.1_n16_bs4_seed1_20261114-182823/` |
| O6 | Plot the O5 metrics: per-step accuracy, top-1 changes and settling steps, entropy, margin and log-gap, JS/TV between consecutive steps (list: NOTATION.md §5) | plots done (2026-11-14 20:50): the dashboard in `dashboard/` covers every metric, for every recording (AGENT_DOCUMENTATION.md §5.3). Reading them: Pablo, next. |
| O8 | *(proposed)* Stopping on hard Sudoku, where a decoded grid can be checked without the solution: compare the exact rule "stop at the first grid with 0 violations" with the signal-based rules of O7 (TV/JS, log-gap, settling), to calibrate the latter where the truth is known. | partly done (2026-11-18): at T=1 (128 puzzles), 0 violations keeps 122/128 at 15.7 NFE; a constant threshold on the worst blank cell's TV keeps it at 10.2 (in-sample; 121/128 at 10.1 cross-validated), and a relaxing one at 6.7–8.3. The signal rules need no verifier and stop the solved puzzles sooner (notebook 2026-11-18 15:00). |
| O7 | Design and test stopping rules for LAW: Prophet-style log-gap threshold, SchED-style threshold that relaxes with progress, stability of top-1 tokens or of the decoded answer over k steps. Measure accuracy against NFE saved, offline on recorded trajectories. | threshold rules done offline, per experiment (2026-11-18, Pablo's request): one signal, constant or relaxing threshold, every threshold swept, in-sample and cross-validated, on the 9 lab-sampler recordings (H5, H11; notebook 2026-11-18 15:00). Tools: the dashboard's "Stopping rules" group, `scripts/stopping_rules.py` (AGENT_DOCUMENTATION.md §5.3, §5.5). Open: rules over k passes (patience, answer stability), thresholds that transfer across experiments, a real early-exit run. |
| O9 | Test variants of the LAW sampler: how the state moves between steps (`record_trajectories.py --state-update`) and where it starts (`--init`; NOTATION.md §3). Each variant is recorded at the existing settings, problems and seed, so it pairs with its lab-sampler run. | two variants done (2026-11-16): the `flow` update is worse in all six paired runs, four from random tokens and two from random mixtures (H8); the `gauss` start (random mixtures of tokens) changes little with the lab's update and does not rescue `flow` (H9). More variants to come from Pablo. |
| O10 | *(proposed)* Stopping on Maze, as O8 on Sudoku: the maze itself is a verifier (0 violations exactly when the grid is a valid shortest path, NOTATION.md §5 item 8), so "stop at the first valid decode" is exact. Use it to calibrate the signal-based rules (TV/JS, log-gap, settling), and check whether they also work when the sampled decode $\eta_{\mathrm{raw}}$ is noisy. | partly done (2026-11-18, 16 mazes): read the argmax at the stop. With $\eta_{\max}$, a constant threshold on the worst open cell's entropy keeps 15/16 at 16.9 NFE, also cross-validated (17.0), against 23.6 for 0 violations and 113 for a fixed budget. With $\eta_{\mathrm{raw}}$, cross-validation loses 3–4 of 16 to sampling flicker (notebook 2026-11-18 15:00). |

## 5. Hypotheses

| ID | Hypothesis | Status | Evidence |
|---|---|---|---|
| H1 | The local pipeline gives the lab's accuracy. The changes are the flash-attn stand-in, emulated bf16, batch 8 instead of 128, and CPU checkpoint loading; none should change results beyond sampling noise (±2.6 points at n=1319). Expect 39.9% at 64 NFE, T=1. | testing | Shim bit-exact vs reference (`scripts/check_shim.py`); smoke test 2/16 at 8 NFE (paper 8.1%); no full-set result yet |
| H2 | *(proposed)* Running the backbone in fp16 instead of emulated bf16 keeps GSM8K accuracy within noise while sampling about 4–6× faster on Turing (fp16 matmuls 23 TFLOPS vs 3.3) | open | Micro-benchmark only (AGENT_DOCUMENTATION.md §7.4) |
| H3 | *(proposed, from the paper)* Longer fine-tuning hurts at low NFE: the 15k-step checkpoint beats the 50k one at 64 NFE, T=1 (57.4% vs 39.9%) | open | Paper Table 10; not run locally |
| H4 | *(proposed, from Prophet)* **Early answer convergence in LAW:** the decode of the intermediate prediction $\hat p$ is already correct long before the last step, and stays correct. | supported in the pilot and at T=0.3 (n=32; needs T=1) | O5 pilot: all 8 problems that end correct are correct from step 2–7 of 32 onwards. Per-step accuracy reaches its final 50% at step 7. (Notebook 18:40.) T=0.3, 64 NFE, n=32: no correct answer is lost; the argmax answers settle at step 3–23 (median 8), with 2 of 18 oscillating first; final 56% reached at step 23. (Notebook 22:16.) T=0.1, 64 NFE, n=32 (2026-11-16, notebook 21:58): the 16 that end correct are correct from step 3–18 (median 5) and stay correct; final 50% reached at step 18. |
| H5 | *(proposed)* Stability signals visible during sampling detect when the answer has settled: no top-1 changes, JS/TV ≈ 0, a large log-gap, low entropy. A stopping rule built on them saves most of the NFE without losing accuracy. | supported on the 9 lab-sampler recordings, per experiment (16–128 problems) | 2026-11-18 (notebook 15:00): a constant threshold on one signal (the worst slot's JS, TV, entropy or log-gap) keeps the full run's accuracy at 5–21 mean NFE, i.e. 5–27% of $N$, where a fixed budget needs 7–114 and the oracle 3–8. The accuracy holds over a wide range of thresholds (Sudoku 128 × 256: every max blank-cell entropy threshold from $10^{-7}$ to 0.2 nats). Cross-validated, 0–2 problems are lost (Sudoku 121/128 instead of 122). Earlier, pilot: pooled over problems, top-1 changes fall from 5.3% of slots (step 1→2) to 0 by about step 15, later than the answers settle (step ≤ 7). Per problem the picture is sharper (notebook 20:50): for each of the 8 problems that end correct, the step after which no top-1 token changes is within one step of the step from which its answer stays correct. The 8 that end wrong keep changing until step 6–32 (median 14.5). To be tested in O7, on more problems and at T=1. |
| H6 | *(proposed, from Time Is a Feature)* Temporal oscillation, a correct answer later overwritten, is rare in LAW at T=0.1. | open | Pilot: 0 of 16 problems were correct at some step and wrong at the end. 64 NFE, n=32 (notebook 21:58): 1 of 32 (#6, correct at steps 4–5 only). Check at T=1 and on more problems. |
| H7 | *(proposed)* On hard Sudoku, LAW's answer is final as soon as it is correct. The first step whose decoded grid has 0 violations is the step from which the grid stays correct and its blank-cell tokens stop changing. Stopping there keeps the accuracy and saves most NFE. | supported at T=0.3 (n=16, 100 NFE) and T=1 (n=128, 256 NFE); test on the other seeds and on all 2,000 puzzles | All 15 solved puzzles stay solved from their first correct step: steps 1–5 for 14, step 30 for #13. Their blank-cell tokens are final from exactly that step (both decoders), and the max TV over blank cells is below 1e-6 one to two steps later. Stopping at 0 violations would spend 174 NFE instead of 1600, with the same 15/16. The unsolved puzzle (#11) never reaches 0 violations, and its mean TV over blank cells stays at 0.04–0.28. (Notebook 15:58.) Keeping the accuracy is guaranteed: 0 violations means the unique solution. **T=1, 128 puzzles, 256 NFE** (notebook 17:00): 122 solved, each stays solved from its first correct step (median 3, 114 by step 5, max 88), with its blank-cell tokens final from exactly that step (122/122); the max TV over blank cells is below 1e-6 from 2 steps later (median). Stopping at 0 violations: 2,004 NFE instead of 32,768 (−94%), the same 122/128. The 6 unsolved keep 2–30 violations and never reach max TV < 1e-6. **Seed 2**, T=0.3, the same 16 puzzles (notebook 19:06): the 14 solved stay solved from their first correct step (median 3, range 2–10). **Random-mixture start** (`--init gauss`), T=1, 128 puzzles (notebook 21:58): the 117 solved stay solved from their first correct step (median 3, max 68). |
| H8 | *(proposed)* LAW needs the full step $c_{n-1} = \hat p_n E$. The `flow` update hurts because its states are outside the training distribution: they keep a fraction $n/N$ of the random-token embeddings $E(z)$, while the looped pass was trained only on $\hat p E$. | open: flow is worse in all six paired runs; a spread-out start speeds it up but does not close the gap | Flow vs law, with the same problems and $z$ (notebook 19:10): 2/16 vs 8/16, 9/32 vs 18/32, 8/16 vs 15/16, 84/128 vs 122/128. Of the 29 problems (out of 192) that law fails, flow solves 2. Its entropy stays near the first pass's value for many steps, and its answers arrive near the last step (final accuracy reached at step 14/32, 64/64, 97/100, 255/256) and oscillate (Sudoku T=1: 52 of 128 change correctness at least twice; law 0). A test: start the flow from $\hat p_N E$ (the first prediction) instead of $E(z)$, which keeps the gradual steps but removes the noise. **From random mixtures** (`--init gauss`, notebook 21:58) flow still loses: 10/32 vs 18/32 and 89/128 vs 117/128 against `law` from the same start (exact McNemar p = 0.008 and 6e-8). On Sudoku, where the mixture is spread (about 8 of 12 tokens), it converges sooner than from $E(z)$: first correct step median 56 vs 133.5, 36% vs 12% correct at step 64, final 89 vs 84 (not significant). On GSM8K at T=0.1 the mixture is close to one token (top weight 0.69), so that run says little about the noise. |
| H9 | *(proposed)* With the lab's update the starting state hardly matters: the first pass maps any $c_N$ to $\hat p_N E$, so random mixtures of tokens (`--init gauss`) give the same accuracy as random tokens. | consistent at the two settings run (one seed; differences not significant) | Same problems, seed and final-decode noise (notebook 21:58). GSM8K 32 × 64, T=0.1: 18/32 vs 16/32 (discordant 3 vs 1, p = 0.63). Sudoku 128 × 256, T=1: 117/128 vs 122/128 (3 vs 8, p = 0.23), with slower early progress from the mixture (60% vs 76% correct at step 3, 86% vs 93% at step 8). How spread the mixture is depends on $T$ (NOTATION.md §3): GSM8K at T=1 would start near the mean embedding, untested. |
| H11 | *(proposed)* A threshold that relaxes as sampling goes on (SchED-style) does not detect settling sooner than a constant one. It saves NFE only by giving up on problems whose signal never settles, as a step cap does, so it helps only when some problems never settle and $N$ is much larger than the settling time. | supported in-sample on the 9 lab-sampler recordings; cross-validated only on the two 128-puzzle ones | 2026-11-18 (notebook 15:00). Sudoku 128 × 256, worst blank cell's entropy: constant 15.8 NFE, relaxing 8.3 ($b = 4$, in $s$), constant + cap at pass 89 8.0. On the 122 solved puzzles 4.0 → 4.1 NFE; on the 6 unsolved 256 → 94. Gauss start: 24.3 → 10.5. Cross-validated: the same accuracy as constant (121/128) at 7.2 instead of 15.8 NFE. On the 16–32-problem recordings the gain is smaller (GSM8K 8.2 → 5.9, T=0.3 24.6 → 17.6), and cross-validation usually loses one more problem than the constant threshold. On Maze (argmax) it brings nothing. |
| H10 | *(proposed)* On Maze, as on Sudoku (H7), the decoded open cells are final from exactly the step from which the answer stays correct, and the label-free rule "stop at the first decode with 0 violations" keeps the accuracy with a fraction of the NFE. Unlike Sudoku, the sampled decode $\eta_{\mathrm{raw}}$ keeps flipping between correct and not for some mazes while the argmax is stable. | consistent on 16 mazes (one seed, T=1, 256 NFE) | Notebook 13:30. For all 15 solved mazes and both decoders, the step after which no open cell changes is exactly the step from which the decode stays correct, so a solved maze never switches between shortest paths. Correct from step: median 2 for both decoders; argmax 12 of 15 by step 4, max 113. $\eta_{\mathrm{raw}}$ changes correctness 18–43 times on 4 mazes, where argmax changes at most once; only #0 oscillates under argmax too (9 changes, until step 113). Stopping at the first valid $\eta_{\mathrm{raw}}$ decode: 343 NFE instead of 4,096 (−92%), the same 15/16 (argmax: 378). The unsolved maze (#9) never reaches 0 violations (6 at the end: 4 path cells too many and 2 breaks), and its sampled tokens change until step 255. |

## 6. Open questions

- Which slots should a stopping rule look at: all generated slots, the program before the first EOS, or only the answer-relevant lines (the `return` value)? Pooled, slot-level changes go on until about step 15 while answers settle by step 7. Per problem, the last top-1 change is the same whether all slots or only the program are counted, and it tracks answer convergence (H5).
- Do the dynamics hold at T=1 (paper: 33.6% at 32 NFE), where $\hat p$ is far less peaked? At T=0.1 the probability margin saturates at 1.0, so the log-gap is the usable confidence signal (NOTATION.md §5).
- At T=0.1 the sampler rounds $g(h)/T$ to bf16, which makes the tempered logits mostly whole numbers (NOTATION.md §3, item 8). Does that rounding affect accuracy or the stopping signals?
- Is the T=1 vs T=0.1 gap at low NFE (39.9% vs 50.7% at 64 NFE) worth studying, e.g. carry temperature vs. prediction temperature? The sampler uses one temperature for both.
- How much of the remaining runtime is the bf16 emulation versus the 49k-vocabulary softmax and carry matmul? Worth profiling before optimizing (O3).
- Flow update (O9, H8): is it the noise $E(z)$ kept in the state, or the partial step itself, that hurts? Would more steps help? At the same relative progress the state holds the same share of noise for any $N$, and GSM8K at T=0.3 was still improving at its last step. A spread-out start (Sudoku, `--init gauss`) makes flow converge sooner but not much better.
- Initial state (O9, H9): does it matter where $\mathrm{softmax}(\varepsilon/T)$ is nearly uniform, as on GSM8K at T=1 ($c_N$ close to the mean embedding)? So far the mixture was close to one token (GSM8K T=0.1) or spread over about 8 of 12 tokens (Sudoku T=1).
- Maze (H10): the sampled decode $\eta_{\mathrm{raw}}$ flips between correct and not on some mazes while the argmax decode is stable. With 400 cells, rare tokens sampled from a nearly one-hot $\hat p$ are enough to break a path. Token-based signals (settling, token changes) read from $\eta_{\mathrm{raw}}$ then include this noise; should a stopping rule on Maze read the argmax, or $\hat p$ directly? *Partly answered 2026-11-18:* stop on a signal of $\hat p$ (entropy, log-gap) and decode the argmax there. Token changes fail at T=1 under either decoder, because a single quiet pass comes before the answer settles; a rule over k passes may fix that (O7).
- Sudoku: does the immediate settling of H7 hold at T=1, the paper's setting? Is a step-to-step TV that never collapses (puzzle #11) a usable failure signal, for example to restart or to keep sampling?

## 7. Next steps

1. **O6 (Pablo): read the pilot's plots in the dashboard**, `dashboard/index.html` (build and use: AGENT_DOCUMENTATION.md §5.3).
2. *(proposed)* A larger recording to firm up H4–H6: 100–200 problems at 32 NFE, for both T=0.1 and T=1. Each takes about 5–10 min (AGENT_DOCUMENTATION.md §4.6).
3. **O7 (Pablo): read the "Stopping rules" group of the dashboard** (2026-11-18): the sweep of every threshold, the signals compared, the relaxing threshold. Cross-validated numbers: `scripts/stopping_rules.py` (AGENT_DOCUMENTATION.md §5.5).
   - *(proposed)* Rules over k passes: the signal below the threshold for k consecutive passes (patience), or the decoded answer unchanged for k passes (Time Is a Feature). Token changes need this at T=1.
   - *(proposed)* Thresholds that transfer: fit on one experiment and score on another of the same task (Sudoku seed 1 → seed 2, T=0.3 → T=1), once Pablo wants more than per-experiment thresholds.
   - *(proposed)* More problems per recording: with 16–32 problems the no-loss threshold rests on one or two problems, and cross-validation loses 1–2. Then confirm the best rule with a real early-exit run.
4. Get a finished accuracy at 64 NFE, T=1 and compare with 39.9%. Either the full set (about 1.4 h), or a subset (`NUM_EXAMPLES=200`: about 12 min, ±6.8 points). *(proposed)* First make the launcher save records after every batch, so a stopped run can still be scored (re-scoring: AGENT_DOCUMENTATION.md §4.5).
5. *(proposed)* Same checkpoint at 64 NFE with T=0.1 (paper 50.7%): another 1.5 h, a second check of H1.
6. *(proposed)* O3/H2: add an opt-in fp16 (or fp32) backbone path in our launcher. First compare logits against bf16 on a few batches, then run a 64-NFE GSM8K evaluation and compare accuracy with step 4.
7. *(proposed)* Download the from-scratch main checkpoint (`tinygsm/pretrain/law/02_temperature_x_mode_embedding/tinygsm_law_ee_replace_p10_p90_elbo_last_only_temperature_rng_3/9-192000.ckpt`, 2.7 GB) and the 15k fine-tuning checkpoint (H3).
8. *(proposed)* Sudoku against the paper at its setting: 180 NFE, T=1, on all 2,000 validation puzzles (about 25 min with the lab's evaluation) and the three seeds. 128 puzzles at 256 NFE, T=1 gave 95.3% (seed-1 README: 95.7% at 180).
9. ~~*(proposed)* O8: simulate the 0-violations rule and the signal rules (TV/JS, log-gap, settling) offline on the 128-puzzle T=1 recording, and check whether the signal rules stop as early without any solution-free verifier.~~ Done 2026-11-18 (threshold rules; O8 row).
10. O9: Pablo's next sampler variants. Each one is a function in `STATE_UPDATES` or `INITS` (AGENT_DOCUMENTATION.md §4.6), recorded at the existing settings. *(proposed)* The missing cell at GSM8K 32 × 64, T=0.1: random tokens with `flow` (about 6.5 min), to compare the two starts under `flow` there. *(proposed)* For H8: the flow step started from the first prediction $\hat p_N E$ instead of $E(z)$.
11. ~~Commit the `hf/LAW-cs433` bump (c542f0d → acdfd24, the Maze checkpoints) on its own, as the repo's rules ask.~~ Done: committed on 2026-11-17 in `400640a` ("maze"), together with the Maze work rather than on its own.
12. *(proposed)* Maze on more mazes: 128 mazes × 256 NFE at T=1 (about 7.5 min, about 400 MB), then the other three Maze models at the same settings (H10, O10). The paper's setting, 800 NFE on all 1,000 mazes, takes about 3 h with the lab's evaluation; the released checkpoints score 84.5–88.2% there (paper 92.2%).

## 8. Reference numbers

**Paper** (arXiv 2610.30068 v3; Table 10 for 1–64 NFE, main text for 1024). GSM8K test accuracy (%), TinyGSM models, one sample per problem:

| Model (checkpoint) | T | 8 | 16 | 32 | 64 | 1024 |
|---|---|---|---|---|---|---|
| LAW fine-tuned from Duo, bs 512, 50k steps (`finetune/law/..._bs_512/2-50000.ckpt`) | 1 | 8.1 | 21.4 | 33.6 | **39.9** | **48.1** |
| same | 0.1 | 34.2 | 43.1 | 46.6 | 50.7 | 54.0 |
| LAW fine-tuned from Duo, bs 512, 15k steps (`.../0-15000.ckpt`) | 1 | 30.3 | 50.1 | 56.2 | 57.4 | 58.7 |
| same | 0.1 | 29.6 | 39.2 | 44.7 | 47.4 | 53.1 |
| LAW from scratch, temperature range 3 (`pretrain/law/02_.../..._temperature_rng_3/9-192000.ckpt`) | 1 | 4.3 | 12.7 | 21.4 | 27.2 | **42.2** |
| same | 0.1 | 26.4 | 35.4 | 40.8 | 44.0 | 48.8 |
| Duo (ancestral), before LAW fine-tuning | 0.1 | 14.0 | 23.0 | 30.8 | 31.2 | 36.0 |
| Duo | 1 | – | – | – | – | 17.2 |
| LDDM-U | 1 | – | – | – | – | 34.5 |

All values checked against the PDF (`related_work/2610.30068.pdf`). The 1–64 NFE values are from Table 10. The 1024-NFE values are from the text: 48.1 / 54.0 (50k fine-tune), 58.7 / 53.1 (15k fine-tune), and Duo's 17.2 / 36.0 from the abstract and Conclusion; 42.2 (from scratch) and 34.5 (LDDM-U) from the abstract and §4.3; 48.8 (from scratch, T=0.1) from the temperature-regularization ablation (§4.3 Ablations, Figure 7, the ρ=3 run).

**Paper, hard Sudoku:** exact-match accuracy (%) on the 2,000 validation puzzles at 180 NFE, T=1, the only setting reported (Table 1; ablations in Tables 7–9, Suppl. D.1; checked against the PDF):

| Model (run) | Paper | Released checkpoints (`aerdna/LAW-cs433` README, 8 sampling seeds) |
|---|---|---|
| LAW CE reg. ($\rho = 2$, $p = 0.9$): `sudoku-law-ee-replace-p10-p90-ce-last-only-temperature-rng-2` | **96.5** | seed 1: 95.7; seed 2: 95.9; seed 3: 94.4 (mean 95.3) |
| LAW CE no reg., $p = 0.9$ / $p = 0.75$ | 92.2 / 94.5 | – |
| LAW NELBO no reg., $p = 0.9$ | 85.3 | – |
| LDDM-U / Duo / MDLM | 91.0 / 58.4 / 30.2 | – |

**Paper, Maze-Hard 20×20:** valid-solution accuracy (%) on the 1,000 validation mazes at T=1 (any shortest path; maze copied). Figure 3 plots 1 to 800 NFE; only these values are in the text (§4.2, Suppl. D.6; checked against the PDF):

| Model (run) | 4 NFE | 800 NFE | Released checkpoints, 800 NFE (`hf/LAW-cs433` README; exact match with the label in parentheses) |
|---|---|---|---|
| LAW⋆: NELBO, $M = 2$, $p = 0.75$, $\rho = 2$ (`maze-hard`, `-seed2`, `-seed3`) | **90.9** | **92.2** | seed 1: 87.3 (79.9); seed 2: 85.8 (77.9); seed 3: 84.5 (76.7) |
| The same without regularization (`maze-hard-noreg`) | – | 91.7 | seed 1: 88.2 (81.1) |

The paper also says LAW is the most accurate model from 2 to 64 NFE, and that LDDM-M is slightly more accurate from 512 NFE (both about 92%).

**Ours** (regenerate with `.venv/bin/python scripts/summarize_runs.py`):

| Run (under `runs/gsm8k-ft50k/`) | NFE | T | n | Accuracy | 95% CI | Paper | Duration |
|---|---|---|---|---|---|---|---|
| `smoke_steps8_n16` | 8 | 1 | 16 | 12.5% (2/16) | [0.0, 31.2] | 8.1 | 17 s |
| `steps64_T1.0_nall_20261114-154223` | 64 | 1 | 1319 | *stopped at 496/1319, no result* | | 39.9 | 34 min |
| `steps32_T0.1_n16_bs4_check-recorder` (batch 4) | 32 | 0.1 | 16 | 50.0% (8/16) | [25.0, 75.0] | 46.6 | 42 s |
| `raw_data/gsm8k-ft50k/steps32_T0.1_n16_bs4_seed1_20261114-182823` (trajectory recorder; same samples as the row above) | 32 | 0.1 | 16 | 50.0% (8/16) | | 46.6 | 4.3 min |
| `raw_data/gsm8k-ft50k/steps64_T0.3_n32_bs4_seed1_20261114-220954` (trajectory recorder) | 64 | 0.3 | 32 | 56.2% (18/32) | | – | 4.4 min |
| `raw_data/gsm8k-ft50k/steps32_T0.1_n16_bs4_seed1_flow_20261116-185722` (**`flow` update**, O9) | 32 | 0.1 | 16 | 12.5% (2/16) | | (46.6 with the LAW update) | 1.7 min |
| `raw_data/gsm8k-ft50k/steps64_T0.3_n32_bs4_seed1_flow_20261116-185910` (**`flow` update**, O9) | 64 | 0.3 | 32 | 28.1% (9/32) | | – | 6.5 min |
| `raw_data/gsm8k-ft50k/steps64_T0.1_n32_bs4_seed1_20261116-213135` (trajectory recorder) | 64 | 0.1 | 32 | 50.0% (16/32) | | 50.7 | 5.8 min |
| `raw_data/gsm8k-ft50k/steps64_T0.1_n32_bs4_seed1_gaussinit_20261116-213722` (**`gauss` init**, O9) | 64 | 0.1 | 32 | 56.2% (18/32) | | (50.7 with the LAW sampler) | 5.9 min |
| `raw_data/gsm8k-ft50k/steps64_T0.1_n32_bs4_seed1_gaussinit_flow_20261116-214314` (**`gauss` init, `flow` update**, O9) | 64 | 0.1 | 32 | 31.2% (10/32) | | (50.7 with the LAW sampler) | 6.3 min |

Hard Sudoku, `sudoku-hard` (runs under `runs/sudoku-hard/`):

| Run | NFE | T | n | Accuracy | Paper | Duration |
|---|---|---|---|---|---|---|
| `smoke_steps16_T1.0_n4` | 16 | 1 | 4 | 4/4 | – (96.5 at 180 NFE) | 8 s |
| `steps100_T0.3_n16_bs64_check-recorder` (= the recording `raw_data/sudoku-hard/steps100_T0.3_n16_bs64_seed1_20261116-154742`, identical grids) | 100 | 0.3 | 16 | 93.8% (15/16) | – | 14 s |
| `steps256_T1_n128_bs64_check-recorder` (= the recording `raw_data/sudoku-hard/steps256_T1_n128_bs64_seed1_20261116-164937`, identical grids) | 256 | 1 | 128 | 95.3% (122/128) | 96.5 at 180 NFE (README seed 1: 95.7) | 2 min 34 s |
| `steps100_T0.3_n16_bs64_seed2_check-recorder` (**seed 2**; = the recording `raw_data/sudoku-hard/steps100_T0.3_n16_bs64_seed2_20261116-190548`, identical grids) | 100 | 0.3 | 16 | 87.5% (14/16) | – | 14 s |
| `raw_data/sudoku-hard/steps100_T0.3_n16_bs64_seed1_flow_20261116-185347` (**`flow` update**, O9; recording only) | 100 | 0.3 | 16 | 50.0% (8/16) | – | 14 s |
| `raw_data/sudoku-hard/steps256_T1_n128_bs64_seed1_flow_20261116-185422` (**`flow` update**, O9; recording only) | 256 | 1 | 128 | 65.6% (84/128) | (96.5 at 180 NFE with the LAW update) | 2 min 55 s |
| `raw_data/sudoku-hard/steps256_T1_n128_bs64_seed1_gaussinit_20261116-214936` (**`gauss` init**, O9; recording only) | 256 | 1 | 128 | 91.4% (117/128) | (96.5 at 180 NFE with the LAW sampler) | 2 min 55 s |
| `raw_data/sudoku-hard/steps256_T1_n128_bs64_seed1_gaussinit_flow_20261116-215232` (**`gauss` init, `flow` update**, O9; recording only) | 256 | 1 | 128 | 69.5% (89/128) | (96.5 at 180 NFE with the LAW sampler) | 2 min 53 s |

Maze-Hard 20×20, `maze-hard` (runs under `runs/maze-hard/`; valid solution, exact match in parentheses):

| Run | NFE | T | n | Accuracy | Paper | Duration |
|---|---|---|---|---|---|---|
| `steps256_T1_n16_bs16_check-recorder` (= the recording `raw_data/maze-hard/steps256_T1_n16_bs16_seed1_20261117-131851`, identical grids) | 256 | 1 | 16 | 93.8% (15/16; exact 15/16) | – (90.9 at 4 NFE, 92.2 at 800) | 1 min 1 s (recording: 71 s) |

## 9. Constraints and resources

- **GPU:** RTX 2060 6 GB (Turing): no flash-attn, emulated bf16. GSM8K costs about **75 s × NFE** for the full test set, so 64 NFE ≈ 1.4 h and 1024 NFE ≈ 21 h. One run at a time.
- **CPU/RAM/disk:** Ryzen 7 5800X (8 cores / 16 threads), 30 GB RAM, about 760 GB free. Every checkpoint is about 2.7 GB.
- **Released checkpoints:** OWT (LAW, LDDM, baselines) and TinyGSM (LAW from scratch with ablations, fine-tuned from Duo, LDDM). Full list: `find hf/law -name '*.ckpt'`. TinyGSM baselines are in [`jdeschena/s-flm`](https://huggingface.co/jdeschena/s-flm). Hard Sudoku: three training seeds of the main run in [`aerdna/LAW-cs433`](https://huggingface.co/aerdna/LAW-cs433), 457 MB each.
- **Sudoku is cheap here:** recording 16 puzzles at 100 steps takes 16 s (0.08 s per step for one batch of 16, 0.35 GiB).
- **Maze is cheap too, but slower per step:** 0.21 s per step for a batch of 16 mazes (800 tokens), 0.9 GiB; 16 mazes at 256 steps take 71 s to record, and the lab's 1,000 mazes at 800 NFE about 3 h. The mazes are generated once (21.5 min). Released checkpoints: four in `aerdna/LAW-cs433/maze/`, 128 MB each.
