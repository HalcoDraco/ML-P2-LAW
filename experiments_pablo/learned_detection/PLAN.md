# Learned detection: has a LAW run settled, and is it wrong for good?

Pablo's request of 2026-11-29. **Status: Phases 1, 2 and 3 done (2026-11-30; report `learned_detection.ipynb`, Parts I–III; summary `SUMMARY.md`; files in [README.md](README.md)), with step 3b (§12).** On 2026-11-30 Pablo decided to continue with Phase 2, then Phase 3, and restated his objectives; §1.5 lists them and the parts of this plan they changed (each job still needs his confirmation). Phase 2 added two configurations after its planned fits, from their failure analysis, so post hoc (§5, Phase 2: `clip` and `robust`). This file is the plan followed. Every count below quoted from the RTX 2060 halves (§1.2, §1.4) was recounted on the A100 halves in the report's §2 and §10 (they are close; H19 holds).

**Since 2026-11-29 the whole study runs on sciCORE's A100s** (Pablo's decision): every recording, those of Phase 1 included, is made there by `run_recordings.py`, and the analysis runs in CPU jobs there. The setup is done and tested, and the costs are measured (§2.3; AGENT_DOCUMENTATION.md §10). The RTX 2060 recordings of the halves (`old/settle_detection/data/`) are not in the cluster's clone, and they must not be mixed with A100 recordings in any case. So every count below that comes from them (§1.2, §1.4, §2.2's table) is to be redone on the A100 recordings before any model is fitted (§5.0).

The two earlier studies used one per-pass signal and a threshold. One predicted when a problem has settled (O14, H15, [old/settle_detection/](old/settle_detection/)), the other which problems end wrong (O12, H13, [old/wrong_detection/](old/wrong_detection/)). This study replaces the threshold with small classifiers that read several signals at once and are conditioned on the pass. It also adds Pablo's final target: a problem that is wrong and will not be corrected. Both earlier studies moved into `old/` on 2026-11-29; only their paths changed. This study reads their recordings and their split.

- **Phase 1** (Pablo's points 1–2) runs on the halves, recorded again on the A100 (§2.1, §2.3), then on CPUs.
- **Phase 2** (points 3–5) needs new recordings on a grid of $N$ and $T$ (§2.2). On the RTX 2060 that was about 5.5 h of GPU, to approve after Phase 1. On the A100 it is about 0.5 h of GPU stage, roughly 0.8 allocated GPU-hours (§2.3), so it can be recorded together with Phase 1 if Pablo agrees (§10).
- **Phase 3** (point 6) runs only if the first two work.

The report will be `learned_detection.ipynb`, findings first, like the earlier reports. The results go into the research notebook and the plan (`experiments_pablo/RESEARCH_PLAN.md`: O16, H18–H20). Notation: [NOTATION.md](../../NOTATION.md); pass $s = 1, \dots, N$ runs at time $t_s = 1 - (s-1)/N$. Paths are relative to the repo root, except `old/`, `data/` and `dev/`, which are this folder's.

## Index

1. [Question](#1-question): [Pablo's request](#11-pablos-request), [where the threshold studies stopped](#12-where-the-threshold-studies-stopped), [labels and four states](#13-labels-and-four-states), [what the labels already say](#14-what-the-labels-already-say), [Pablo's objectives, 2026-11-30](#15-pablos-objectives-2026-11-30)
2. [Data](#2-data): [Phase 1, the halves](#21-phase-1-the-halves), [Phase 2, a grid of N and T](#22-phase-2-a-grid-of-n-and-t)
3. [Features](#3-features)
4. [Models](#4-models)
5. [Experiments](#5-experiments)
6. [Evaluation](#6-evaluation)
7. [Overfitting and correlated signals](#7-overfitting-and-correlated-signals)
8. [Report and figures](#8-report-and-figures)
9. [Hypotheses](#9-hypotheses)
10. [Choices to confirm with Pablo](#10-choices-to-confirm-with-pablo)
11. [What changed from Claude Chat's brief](#11-what-changed-from-claude-chats-brief)
12. [Procedure](#12-procedure)
13. [Estimate](#13-estimate)
14. [Files](#14-files)

## 1. Question

### 1.1 Pablo's request

Train simple models that predict, at every pass $s$ of a run and from signals visible during sampling:
- whether the problem has settled;
- whether it is wrong;
- finally, whether it is wrong and will not be corrected.

He gave six steps:

1. Two models, one for settled and one for wrong, combined with an AND.
2. One model for "wrong and will not be corrected" directly.
3. Points 1–2 are fitted for one task, $N$ and $T$; then one model across $N$.
4. The same across $T$.
5. Across $N$ and $T$ together: one model per task.
6. If 1–5 work: which tokens are wrong.

His two worries are overfitting and how strongly the signals are correlated: entropy, margin, log-gap, JS and TV move together.

### 1.2 Where the threshold studies stopped

Numbers on half B, with each rule chosen on half A (2026-11-20 and 24). The settle rules read the decoder that was chosen with them: $\eta_{\mathrm{raw}}$ on GSM8K and Sudoku, argmax on Maze.

| Task (settings) | Settle detection (O14): share of B stopped settled, mean NFE | Wrong detection (O12): accuracy per pass, averaged over passes |
|---|---|---|
| GSM8K ($N = 256$, $T = 0.1$) | 100% rule: 98.0% at 112.5 NFE; 95% rule: 94.9% at 18.9; oracle 10.6 | 70.5% with a threshold per pass (never flagging: 58.6%; constant: 58.9%); AUROC 0.68–0.76 |
| Sudoku ($N = 512$, $T = 1$) | 99.9% at 12.8; 96.0% at 4.3; oracle 3.0 | 99.9% (never flagging: 96.6%); 100% from pass 100 |
| Maze ($N = 512$, $T = 1$) | 99.8% at 51.1; 94.6% at 10.7; oracle 12.0 | 87.4% (never flagging: 86.0%); the grid's violations: 93–97% |

**What is left:**
- **Settling:** one threshold must wait for the few late settlers, so the 100% rules cost 4–11 times the oracle's NFE.
- **Wrong on GSM8K:** the signals drift over the passes more than right and wrong problems differ.
- **Wrong on Maze:** the wrong mazes are confidently wrong.

### 1.3 Labels and four states

For problem $i$ at pass $s$, let $a_i(s) \in \{0, 1\}$ be the correctness of the **argmax** decode of $\hat p$ (`correct_argmax`; NOTATION.md §5, item 1), and $s^\star_i$ its settling pass (NOTATION.md §5, "Stopping rules and settling"). The labels are:

$$S_i(s) = \mathbb 1[s \ge s^\star_i]\ \ \text{(settled)}, \qquad W_i(s) = 1 - a_i(s)\ \ \text{(wrong now)}, \qquad F_i = 1 - a_i(N)\ \ \text{(ends wrong)},$$

$$Y_i(s) = S_i(s)\,W_i(s) = S_i(s)\,F_i\ \ \text{(wrong at every pass from } s \text{ to } N\text{: wrong, and not corrected).}$$

Together, $S$ and $a$ put every (problem, pass) in one of four states, and Pablo's targets are unions of them:

| State | $S_i(s)$ | $a_i(s)$ | Meaning | Part of |
|---|---|---|---|---|
| done | 1 | 1 | correct, and stays correct up to pass $N$ | $S$ |
| doomed | 1 | 0 | wrong, and stays wrong up to pass $N$ | $S$, $W$, $Y$ |
| on its way | 0 | 0 | wrong now, correct at pass $N$ | $W$ |
| at risk | 0 | 1 | correct now, wrong at pass $N$ (overwritten, H6) | — |

So a stopping rule looks for done or doomed, a give-up or restart rule looks for doomed, and a run worth continuing is on its way.

- **Settling follows the correctness** (Pablo's definition of 2026-11-24, O14), not the decoded answer. A wrong answer that turns into another wrong answer has settled. For "not corrected", that is what matters.
- **Argmax, not $\eta_{\mathrm{raw}}$:**
  - Sampling the decode adds noise that no signal can predict. Under $\eta_{\mathrm{raw}}$, the mazes of the halves settle at pass 32–34 on average instead of 9–12, because cells are drawn off a $\hat p$ that no longer changes (H10, H14).
  - On GSM8K and Sudoku, the two decoders' correctness differs on 0.04–0.2% of the (problem, pass) pairs and on at most one problem at pass $N$.
  - A rule that stops a run decodes the argmax at the stop, which O14 allows.
- **The "doomed" variant of Claude Chat's brief**, $W_i(s)\,F_i$ (wrong now and at the end, whatever happens in between), differs from $Y$ on 0–4 problems per half. It is computed as a check, not modelled.

### 1.4 What the labels already say

Counted on the halves (argmax; 2026-11-29):

| | GSM8K A / B | Sudoku A / B | Maze A / B |
|---|---|---|---|
| Problems | 256 / 256 | 1000 / 1000 | 500 / 500 |
| End wrong ($F_i = 1$) | 128 / 107 | 40 / 34 | 67 / 70 |
| …of which wrong at every pass ($s^\star_i = 1$) | 126 / 103 | 40 / 34 | 67 / 69 |
| End correct, and correct at every pass | 0 / 1 | 1 / 5 | 237 / 241 |
| Median $s^\star_i$ (largest) | 2 (125) / 4 (254) | 2 (261) / 2 (59) | 1 (411) / 1 (511) |
| Settle after pass 100 | 3 / 5 | 3 / 0 | 14 / 13 |
| Not yet settled at pass 1, 5–8, 17–64, after 64 (B) | 152, 100, 25, 6 | 961, 37, 4, 0 | 190, 41, 32, 23 |

Three consequences shape the plan:

1. **Here, LAW does not correct a wrong answer.** A run whose argmax decode ends wrong was wrong at every pass in 97–100% of cases (H19).
   - So $Y_i(s) = F_i$ at every pass, for all but 0–4 problems per half. Pablo's final target is the wrong-detection question of O12, asked at every pass, and points 1 and 2 target the same label at these settings.
   - They stay in the plan: they cost little, and other $N$ and $T$ may differ (§5.6). But the information is in two questions:
     - which problems end wrong ($F$);
     - when the others become correct for good ($S$ where $F_i = 0$).
2. **On Sudoku and Maze, "wrong now" needs no answer key:** $W_i(s) = 1$ exactly when the decoded grid has violations (NOTATION.md §5, items 7–8). On B, "violations now" predicts $F_i$ as follows:
   - Sudoku: right for 52%, 86%, 96% and 99.1% of the puzzles at passes 2, 3, 5 and 10 (never flagging: 96.6%).
   - Maze: right for 87%, 92%, 95%, 95% and 98% of the mazes at passes 2, 3, 5, 10 and 100 (never flagging: 86.0%).

   On these two tasks, a learned detector must beat this check: early in the run, and on the late settlers. On GSM8K the same check needs the answer key (85% at pass 10, 94% at pass 20). There, "wrong now" is as hard to predict as "ends wrong".
3. **Most rows are trivial.** $S = 1$ for 96–99.6% of the (problem, pass) pairs; the unsettled ones sit in the first passes and in a few late settlers. Pooled row scores are inflated by the late passes, so every metric is reported per pass bin (§6).

### 1.5 Pablo's objectives (2026-11-30)

After Phase 1, Pablo restated what the study is for. Where the plan did not serve these goals, it was changed that day (the sections in brackets).

- **For any $N$ and $T$, two calibrated probabilities at every pass:** that the problem has settled, $\hat P(S_i(s))$, and that its answer is wrong, $\hat P(F_i)$. Once a problem has settled, $W = F$, so the second is also "the current answer is wrong". Pablo prefers to have it conditioned on settling, $\hat P(F \mid S = 1)$ (the chain rule, §5.1 (c)), beside the unconditioned $\hat P(F)$. He wants one model per task that is robust to $N$ and $T$, conditioned on them if that helps (Phase 2, §5.4–5.6).
- **These probabilities will feed a policy that is not part of this study:**
  - settled and right (**done**): stop and decode;
  - settled and wrong (**doomed**): change the dynamics, by spiking $T$, moving the time conditioning, or resetting the problem;
  - otherwise: continue.

  Phase 1 scored only the doomed branch (the give-up rule) and the stop on $S$ alone, which also stops the doomed runs. The done branch is now scored as well, and so are both branches together (§5.2, §6).
- **In a doomed run, which slots are wrong** (Phase 3, point 6). A later policy could then change the temperature of only those slots, or reset only them. So Phase 3 is part of the study, aimed at the doomed runs, and Maze gets a definition of a wrong cell.
- **Metrics robust to class imbalance:** every accuracy is reported with the F1 of the rarer class, its precision and its recall (§6). Phase 1's tables get F1 too (§12, step 3b).

## 2. Data

### 2.1 Phase 1: the halves

The problems, chunks and seeds of the settle-detection study's 24 recordings (its split, `old/settle_detection/splits.json`), **recorded again on the A100** into `data/recordings/` (`run_recordings.py --phase 1`, §2.3). They are the same problems, so the B numbers still compare with O12 and O14, but no longer exactly. The recordings differ from the RTX 2060's (§2.3), and the batch sizes changed: Sudoku 250, Maze 125 and GSM8K 32, against 64, 16 and 4.

| Task | Model | $N$ | $T$ | Problems, A + B | Recordings | Batch (A100) | Size |
|---|---|---|---|---|---|---|---|
| GSM8K | `gsm8k-ft50k` | 256 | 0.1 | 256 + 256 | 4 + 4 chunks of 64 | 32 | 1.2 GB |
| Sudoku | `sudoku-hard` | 512 | 1 | 1000 + 1000 | 4 + 4 chunks of 250 | 250 | 4.5 GB |
| Maze | `maze-hard` | 512 | 1 | 500 + 500 | 4 + 4 chunks of 125 | 125 | 5.4 GB |

Chunk $k$ of half A has seed $100 + k$, and chunk $k$ of B has seed $200 + k$.

**Everything a feature needs is stored** (AGENT_DOCUMENTATION.md §5.2), so no logging change is needed:
- per slot and pass: entropy, margin, the top-1 and top-2 log-probabilities, JS and TV to the previous pass (and to step 0 at pass 1, in `step0.npz`), the sampled tokens, and the top 16 of $\hat p$ (GSM8K) or all of it (Sudoku, Maze);
- per pass and decoder: the decode's correctness, its answer and status, and for the grids its violations.

No logits are stored, but the logit gap is exact: $g^{(1)} - g^{(2)} = T\,(\log p^{(1)} - \log p^{(2)})$. For Sudoku and Maze, the untempered $\mathrm{softmax}(g)$ is exact too, from `topk.npz`.

The recordings in `raw_data/` at other $N$ and $T$ have 16–128 problems each: too few to train on. Three sets of them hold the same problems at several $N$; they give the check in §2.2.

### 2.2 Phase 2: a grid of $N$ and $T$

Pablo's points 3–5; to approve after Phase 1.

**Which clock?** On the same problems at several $N$ (seed 1, argmax; median over problems of the mean TV over all generated slots), the early passes do not depend on $N$. The late settlers do.

| Set | $N$ | Median $s^\star$ | Largest $s^\star$ | TV at pass 2 | TV at pass 8 |
|---|---|---|---|---|---|
| Sudoku, first 32 puzzles, $T = 1$ | 64, 128, 256, 512 | 2, 3, 3, 3 | 6, 51, 87, 146 | 0.142–0.143 | $(3.0$–$7.6) \times 10^{-8}$ |
| Maze, first 16 mazes, $T = 1$ | 16, 64, 256, 2048 | 2 at every $N$ | 10, 32, 113, 870 | $(2.1$–$2.3) \times 10^{-3}$ | $(0.4$–$2.0) \times 10^{-6}$ |
| GSM8K, first 16 problems, $T = 0.1$ | 64, 128, 256 | 2 at every $N$ | 18, 20, 11 | 0.040–0.045 | $(1.0$–$1.8) \times 10^{-3}$ |

- **Early in the run, the clock is the pass count $s$.** The step $\Delta t = 1/N$ shrinks 8, 128 and 4 times across these sets, yet a pass changes $\hat p$ by the same amount. The passes iterate towards a fixed point, as they do at a constant $t$ (O13, test 3).
- **Late in the run, it is closer to $t$.** On Sudoku and Maze, the latest settling passes grow with $N$, at 0.1–0.6 of the run. On GSM8K's 16 problems they do not.
- **So a model across $N$ gets both clocks**, $\ln s$ and $t_s$, and change per pass. Change per unit time (JS divided by $\Delta t$, as Claude Chat's brief suggests) would spread the early curves apart by a factor $N$, so it is only an ablation (§5.4).
- These are small sets with one seed. Phase 2 checks the same thing on its own data first.

**The grid:**

| Task | Model | $N$ (at the base $T$) | $T$ (at a fixed $N$) | Problems | New recordings | RTX 2060 (planned) | A100: alone, of it GPU stage | Disk |
|---|---|---|---|---|---|---|---|---|
| Sudoku | `sudoku-hard` | 32, 64, 128, 256, (512) at $T = 1$ | 0.1, 0.5, 2 at $N = 32$ and $128$ | chunks A0 + B0: 250 + 250 | 10 settings × 2 chunks | 45–50 min | 19 min, 2 min | 2.1 GB |
| Maze | `maze-hard` | 32, 64, 128, 256, (512) at $T = 1$ | 0.1, 0.5, 2 at $N = 32$ and $128$ | A0 + B0: 125 + 125 | 10 × 2 | about 1 h | 15 min, 2 min | 2.5 GB |
| GSM8K | `gsm8k-ft50k` | 64, 128, (256) at $T = 0.1$ | 0.3, 1 at $N = 64$ | A0, A1 + B0, B1: 128 + 128 | 4 × 4 | about 3.7 h | 60 min, 25 min | 0.7 GB |

The settings in parentheses are the halves' (Phase 1). In total about **5.3 GB**. On the RTX 2060 the grid was about 5.5 h of GPU. On the A100 it is 1.6 h of recording time if the 56 recordings run one after another, 0.49 h of it GPU stage, and about 0.8 allocated GPU-hours in a queue that shares the GPUs (§2.3). The "A100" column is the queue's cost model (`run_recordings.py`), measured on 2026-11-29.

- **Problems and seeds.** Each new recording uses a chunk of the halves with that chunk's seed and batch size, so it pairs with the Phase 1 recording of that chunk by problem, batch and seed. The sampler draws only $z$ and the final decode's noise from the global stream, the same amounts whatever $N$ and $T$, so each batch starts from the same initial tokens $z$ at every setting. Sudoku and Maze have one batch per chunk; GSM8K has two of 32, and each pairs. The pilot checks this in `step0.npz`.
- **Use for points 3–5:**
  - Point 3 is the $N$ column.
  - Point 4 is the $T$ column together with the base $T$ at the same $N$: Sudoku and Maze at $N = 128$, and again at 32; GSM8K at $N = 64$.
  - Point 5 uses every setting of a task.
- **Temperatures.** Sudoku and Maze use the config sweep's values (O15: 0.1, 0.5, 1, 2), so the two studies share them. Both checkpoints were trained with carry temperatures in $[0.5, 2]$, so $T = 0.1$ is outside the training range. The paper reports GSM8K at 0.1 and 1.
- **Sudoku has few wrong puzzles:** about 10 per chunk at $T = 1$. So on Sudoku, points 3–5 are mostly about settling (choice in §10).
- **Cost.** On the RTX 2060 (the queue log of 2026-11-20), per problem and pass: 5.2 ms (Sudoku), 13.7 ms (Maze) and 163 ms (GSM8K, mostly the scoring of both decodes). On the A100, the GPU stage takes 0.26 ms, 0.58 ms and 18 ms, and the CPU work after it 1.3, 1.5 and 6 ms (GSM8K's sandbox comes on top: 0.02–0.04 s per distinct program). GSM8K at $T = 1$ produces more distinct programs (5,043 against about 1,100 per 64 problems at $N = 64$), and so more to score (§2.3).
- **Where the recordings go:** `data/recordings/<model>/<chunk>_steps<N>_T<T>_n<P>_bs<b>_seed<s>/`, git-ignored and outside `raw_data/`, with the re-recorded halves (§2.1).
- **The queue,** `run_recordings.py` (written 2026-11-29; its docstring has the details) lists all 92 runs of the study with their status and estimated cost: Phase 1 (`--phase 1`), the grid (`2`) and the optional second seed (`seed2`). With `--run` it records what is missing:
  - inside a Slurm job, over every GPU of it, up to `--per-gpu` (3) recordings per GPU as memory allows, dearest first, starts on one GPU `--stagger` (30 s) apart;
  - it refuses to start if `nvidia-smi` shows another process;
  - it moves an incomplete folder aside;
  - it logs to `data/queue.log`;
  - it stops starting new recordings when `data/STOP` exists, after a failure, or when one would not end before the job's time limit;
  - `--pilot` cuts every run to 8 problems × 8 passes, into `data/pilot/`, to test the queue (done 2026-11-29, §2.3).
- **Optional, for a restart policy:** a second seed of half B at the base settings, seed $300 + k$ for chunk B$k$ (`--phase seed2`). It was 4.7 h of GPU on the RTX 2060; on the A100 it is 0.4 h of GPU stage, about 0.6 allocated GPU-hours. A run given up as doomed could then be replaced, offline, by the other seed's run (§6). No problem of the halves has two seeds today.

### 2.3 On sciCORE: where the recordings are made, and what they cost

Pablo decided on 2026-11-29 to run the whole study on sciCORE's A100s, the halves of Phase 1 included, so that no comparison mixes machines. AGENT_DOCUMENTATION.md §10 has the setup, the job scripts and every measurement, and `experiments_pablo/AGENTS.md` ("Pablo's compute clusters") has his rules. In short: no job without his confirmation and its estimated GPU-hours, `sbatch --test-only` first, nothing outside the repo's folder, and A100s only.

**Why the halves are recorded again.** The lab's evaluation at identical settings, seed, batch and problems on the A100 and on the RTX 2060 gave the same final answer for 5/16 GSM8K problems (16 × 32, $T = 0.1$), 123/128 Sudoku puzzles (128 × 256, $T = 1$) and 16/16 mazes (16 × 256). On GSM8K the trajectories differ, not just their last bits. The labels of §1.4 and the reference numbers of §1.2 will move with them, so they are recomputed on the A100 halves (§5.0).

**Settings on the A100** (measured; AGENT_DOCUMENTATION.md §10.3–§10.4):
- one batch per chunk for Sudoku (250) and Maze (125); for GSM8K two batches of 32 per chunk (16 GiB each), so that two GSM8K recordings share one A100 40 GB;
- `--metrics batched` for Sudoku and Maze: it gives bit-identical recordings, with metrics 35–50 times faster than the loop. GSM8K keeps `loop`, since its prompts differ in length;
- per recording alone, the GPU stage is 0.26 ms (Sudoku), 0.58 ms (Maze) and 18 ms (GSM8K) per problem and pass, followed by CPU work (scoring, writing, compressing) of 1.3, 1.5 and about 6 ms, plus GSM8K's sandbox. A recording alone keeps the GPU busy 14% (Sudoku), 24% (Maze) and 68% (GSM8K, base chunk) of its time. Three at once on one GPU, one per task, finished in 169 s against about 322 s one after another;
- the queue therefore runs up to 3 recordings per GPU (two GSM8K at most), started 30 s apart, over every GPU of the job. Its pilot (2026-11-29, job 34938607) ran all 92 runs cut to 8 problems × 8 passes on 2 GPUs: all 56 distinct pilot recordings in 200 s, no failure, each on the GPU the queue gave it, and every two of one chunk and seed at different $T$ start from identical $z$ (20/20 pairs).

**Cost of the recordings.** The table is a simulation of the queue with its measured cost model, on the `a100-fast` node (4 A100s, 128 CPUs, jobs of at most 6 h), assuming sharing gains nothing on the GPU, so it is conservative: in the tests, sharing gave 1.2–1.9 times the throughput. CHF is given at the internal rate (0.20 per GPU-hour, 0.002 per CPU-hour) and the external academic one (0.80, 0.008); which one applies is not known (`experiments_pablo/AGENTS.md`, "Fees").

| Recordings | Their time alone, of it GPU stage | Wall time, 4 GPUs | Allocated | CHF internal / external |
|---|---|---|---|---|
| Phase 1: 24 | 1.9 h, 0.82 h | about 20 min | 1.2–1.4 GPU-h, 40–45 CPU-h | 0.3–0.4 / 1.3–1.5 |
| Phases 1 + 2: 80 | 3.5 h, 1.31 h | about 30 min | 1.9–2.2 GPU-h, 60–70 CPU-h | 0.5–0.6 / 2.0–2.3 |
| Phases 1 + 2 + seed2: 92 | 4.4 h, 1.73 h | about 35–40 min | 2.4–2.8 GPU-h, 80–90 CPU-h | 0.6–0.7 / 2.6–3.0 |

On one GPU (`--gres=gpu:1 --cpus-per-task=32`) the same work takes about 4 times longer, for the same GPU-hours: Phase 1 in about 70 min, Phases 1 + 2 in about 2 h. On 2026-11-29 `a100-fast` was idle, while `a100` had all 40 GPUs busy and starts hours away, so check `sbatch --test-only` first. Disk: about 16 GB of recordings in `data/recordings/` (Phase 1 11 GB, grid 5.3 GB, seed2 5.5 GB).

**Commands** (from the repo root, after `source scripts/scicore/env.sh`; each `sbatch` only with Pablo's confirmation):

```bash
.venv/bin/python experiments_pablo/learned_detection/run_recordings.py --phase all     # status, estimates
.venv/bin/python experiments_pablo/learned_detection/run_recordings.py --phase 1,2 --simulate 4   # the job's cost
sbatch --test-only scripts/scicore/queue.sbatch experiments_pablo/learned_detection/run_recordings.py --run --phase 1,2
sbatch scripts/scicore/queue.sbatch experiments_pablo/learned_detection/run_recordings.py --run --phase 1,2
tail -f experiments_pablo/learned_detection/data/queue.log
sacct -j <job id> --format=JobID,JobName,Partition,QOS,AllocTRES%60,Elapsed,TotalCPU,State -P  # cost, notebook
```

**The analysis** (features, fits, report) runs in CPU jobs (`scripts/scicore/cpu.sbatch`, partition `scicore`), not on the login node. Give every scikit-learn fit `n_jobs` or OpenMP threads equal to the job's CPUs: inside a job, `os.cpu_count()` returns the node's 128.

## 3. Features

All features are causal: a feature at pass $s$ uses passes $0, \dots, s$ only (step 0 is the first pass's input).

**Region.** Slot statistics are taken over each task's default region from the earlier studies, read from the current argmax decode: GSM8K's program (the slots before the first EOS), Sudoku's blank cells, Maze's open cells. Prompt slots are never stored.

**Scale.** Every metric enters as $\log_{10}$, floored at $10^{-45}$ (the float32 floor), like the threshold studies' scores $q$. So one feature with a constant threshold is exactly one of the old rules.

**Exact zeros.** JS and TV are often exactly 0 (bit-identical bf16 logits, NOTATION.md §5), so the share of zeros is a feature of its own.

| Group | Features at pass $s$ |
|---|---|
| **C**, confidence | entropy: mean, max, 90th percentile; log-gap: mean, min, 10th percentile; top-1 surprisal: mean, max; share of near ties (log-gap below 1 nat); margin: mean, min (Sudoku and Maze only; at $T = 0.1$ it saturates) |
| **D**, change since pass $s - 1$ | TV and JS: mean, max; share of slots with TV exactly 0; share of slots whose argmax token changed; whether the answer changed (GSM8K: the program's returned value or status; Sudoku, Maze: the decoded grid) |
| **H**, history | passes since the answer last changed, and the same in $t$; answer changes so far; tokens changed so far (the sum of the shares); over the last 4 passes: the max of the max TV, the max and the slope of the mean entropy; the distinct answers among the last 8 passes, and their entropy (the temporal answer entropy of *Time Is a Feature*) |
| **V**, checks without the answer key | Sudoku, Maze: violations of the decoded grid ($\ln(1 + v)$), $\mathbb 1[v = 0]$, and their change since pass $s - 1$; for Maze also its three terms. GSM8K: the program's status (`ok`, `no_answer`, or an error) |
| **Z**, size | region size $\lvert R_{i,s}\rvert$ (GSM8K's program length, Maze's open cells); GSM8K's question length (alone, AUROC 0.62 for $F$ in O12); Sudoku's clue count; Maze's shortest-path length (from the maze, by breadth-first search) |
| **τ**, clock | $s$, $\ln s$, $t_s$; across settings also $\ln N$ and $T$ |

That is about 35 features. Extra feature sets, each tested as an ablation:
- **Phase 1:** a second region, all generated slots (for GSM8K, the program and the tail after it).
- **Phase 2, change per unit time:** $\mathrm{TV}/\Delta t$ and $\sqrt{\mathrm{JS}}/\Delta t$, with $\Delta t = 1/N$. TV scales like a step, and JS like its square.
- **Phase 2, confidence without $T$:** the logit gap ($T$ times the log-gap), and the entropy of $\mathrm{softmax}(g)$ (exact for Sudoku and Maze, from the top 16 for GSM8K).

The features are computed once per recording, for every pass, and cached in `data/features/<model>/<recording>.npz` (versioned, like `settle.py`'s signal cache). Fitting uses a subset of the passes (§7).

## 4. Models

The models form a ladder from the old rules to free interactions. Each step adds one thing, so the report can say what produces a gain. All of them are in scikit-learn 1.4, which is already in the venv.

| | Model | What it adds |
|---|---|---|
| M0 | The old rules, refitted on argmax labels and the same halves: one signal with a constant threshold (`settle.py`, `detect.py`), a threshold per pass, or a 2-parameter schedule ($\tau(1)$ and $b$, NOTATION.md §5) | — (baseline) |
| M1 | Logistic regression on one signal, with coefficients that vary in time: $\operatorname{logit} P = \alpha(\ln s) + \beta(\ln s)\,x$ | The smooth, probabilistic version of a threshold schedule. Its threshold at probability $\lambda$, $\theta(s) = (\operatorname{logit}\lambda - \alpha)/\beta$, is plotted against the old ones |
| M2 | The same on all features: $\operatorname{logit} P = \alpha(u) + \sum_j \beta_j(u)\,x_j$, with $u = \ln s$ | Several signals at once |
| M3 | A decision tree of depth 2–3 | A rule on two or three signals and the pass, as readable as a threshold |
| M4 | Boosted trees in which every tree uses one feature and the clock (`interaction_cst`): $\sum_j f_j(x_j, s)$ | Non-linear shapes per signal, still additive: the plots an EBM would give, without the `interpret` package |
| M5 | Shallow boosted trees with free interactions, with and without monotone constraints | Interactions between signals |

- **Spline basis (M1, M2):**
  - cubic B-splines in $u = \ln s$ (`SplineTransformer`), with knots at $s$ = 1, 2, 4, 8, 16, 64 and $N$: dense where settling happens (median $s^\star$ 1–4 passes out of 256–512). Knots spread evenly in $t$, as the brief proposes, would put the first 50–170 passes, where nearly every problem settles, between the first two knots;
  - standardized inputs, L2 penalty only (ridge, §7), with $C$ chosen by grouped cross-validation on log-loss;
  - across $N$ (Phase 2), $t_s$ and $\ln N$ enter as main effects too, and $u$ against $t$ as the coefficients' variable is an ablation.
- **Boosted trees (M4, M5):**
  - `HistGradientBoostingClassifier` with `max_leaf_nodes` 4 or 8, learning rate 0.05, `min_samples_leaf` 100 or 400, and `l2_regularization` 0 or 1. With the pass grid of §7, 100 rows means several problems;
  - **`early_stopping=False`.** By default it switches on above 10,000 rows and validates on random rows, that is, on passes of the training problems. scikit-learn 1.4 accepts no separate validation set, so the number of trees (up to 1000) is chosen in each grouped fold from `staged_predict_proba`, with a single fit.
- **Monotone constraints:** for binary targets only (scikit-learn rejects them for multiclass), and only where the direction is not in doubt.
  - For $S$: increasing in the passes since the answer changed, the log-gaps and $s$; decreasing in entropy, surprisal, TV, JS and the token changes.
  - For $F$: increasing in entropy, surprisal and violations; decreasing in the log-gaps.
  - Every other feature is free.
- **Calibration:**
  - every probability that is multiplied or thresholded across models is calibrated on the out-of-fold predictions of A: isotonic regression, or Platt scaling where positives are few (Sudoku has 40);
  - B's reliability curves check it;
  - no class weights or resampling, which distort the probabilities. The metrics and thresholds handle the imbalance instead.
- **No neural networks or sequence models:** group H carries the trajectory.

**Which model should fit best?**
- **M2** is the default. It is calibrated, stable when the inputs are correlated, and reduces to Pablo's threshold schedule when only one signal is used.
- **M5** checks whether interactions matter. I expect it to win on Sudoku and Maze, where the regime switches sharply (a grid with no violations, an entropy collapse), and M2 to come close on GSM8K, whose signals drift smoothly.
- **M1 and M3** show how much of the gain one or two signals already give.

## 5. Experiments

### Phase 1: one task at its settings (points 1–2; no GPU)

**5.0 Checks, before any model:**
- **the A100 halves first** (§2.3): recount §1.4's table and H19's numbers on them, and note how they differ from the RTX 2060's. Every number quoted from O12 and O14 in this plan (§1.2, §1.4, §2.2) is the RTX 2060's;
- **labels:** $s^\star_i$ equals `settle.py`'s `sstar_argmax`, and $F_i$ equals the argmax decode's correctness at pass $N$, on every half. `settle.py` reads its own `data/`, so point its `DATA` and `CACHE` at this study's `data/recordings/` and a cache of its own, and select the base setting's recordings (its glob `A*`/`B*` would also take the grid's and seed2's);
- **causality:** the features of a recording cut after pass $s$ equal those of the full recording up to pass $s$, for several $s$ (a test in `dev/`);
- **baseline:** M0, run through `settle.py`'s and `detect.py`'s code on the A100 halves, gives numbers close to the old reports' B numbers with their own decoders (§1.2), but not equal to them, since the recordings differ (§2.3). Reproducing the old numbers exactly is possible only on the RTX 2060 recordings, on Pablo's machine. Then M0 is refitted on argmax labels.

**5.1 Point 1, two models combined.** For each task, fit a model of $S$ and a model of $F$ (the label of O12; once settled, $W = F$), each with M0–M5. Then flag $Y$ in three ways:
- (a) **AND:** $\hat P(S) \ge \lambda_S$ and $\hat P(F) \ge \lambda_F$, with the two thresholds chosen together on A for $Y$;
- (b) **product** $\hat P(S)\,\hat P(F)$ of the calibrated probabilities. It treats $S$ and $F$ as independent given the features, which they are not: the problems that end wrong settle at pass 1;
- (c) **chain rule** $\hat P(S)\,\hat P(F \mid S = 1)$, with the second model fitted on the settled rows of A. Pablo prefers this form (2026-11-30). The settle detector works well, and the wrong detector may improve once it knows that the problem has settled. Once settled, $W = F$, so $\hat P(F \mid S = 1)$ is exactly what the inner branch of his policy asks: is the settled answer right or wrong? Its own test is the following.
  - **Does conditioning help the wrong detector?** On B's settled rows, per pass bin, compare $\hat P(F \mid S = 1)$ with the unconditioned $\hat P(F)$: log-loss, AUROC, PR-AUC, accuracy and F1, with a paired bootstrap over problems and each bin's share of wrong problems. Also compare on the rows that the settle detector flags ($\hat P(S) \ge \lambda_S$), which are where the policy would ask.
  - **What to expect.** On Sudoku and Maze, a settled grid is wrong exactly when it has violations ($W = F$, §1.4), so $\hat P(F \mid S = 1)$ should be nearly the grid check, and the chain rule leaves the work to $\hat P(S)$. GSM8K, where no check gives $W$, is the real test.
  - **Phase 1 already has these fits,** so this needs no new fit (§12, step 3b).

**5.2 Point 2, one model:**
- (d) a binary model of $Y$;
- (e) a 4-class model of the states of §1.3. Its $\hat P(\text{doomed})$ flags $Y$, and $\hat P(\text{done}) + \hat P(\text{doomed})$ decides when to stop. It also gives two by-products:
  - the chance that a wrong answer is fixed later, $\hat P(\text{on its way}) / \big(\hat P(\text{on its way}) + \hat P(\text{doomed})\big)$;
  - the chance that a correct answer is overwritten (H6).

(a)–(e) are compared on B (§6). After §1.4, they should agree everywhere except in the first passes.

**The done branch of Pablo's policy** (§1.5). The same models also give the probability that a problem is done, i.e. settled and right:
- $\hat P(S)\,\big(1 - \hat P(F)\big)$ from the product;
- $\hat P(S)\,\big(1 - \hat P(F \mid S = 1)\big)$ from the chain rule;
- $\hat P(\text{done})$ from the 4-class model;
- for the AND, $\hat P(S) \ge \lambda_S$ and $\hat P(F) < \lambda'_F$.

It is scored as a stop-and-answer rule, alone and together with the give-up rule (§6).

**5.3 Ablations, on A** (inner cross-validation):
- the feature groups (§7);
- the region: the default against all generated slots;
- group V on or off (Sudoku, Maze);
- the pass grid against all passes weighted $1/s$;
- monotone constraints on or off.

### Phase 2: across $N$ and $T$ (points 3–5; recordings first, §2.2)

Each target ($S$, $F$ and $F \mid S$; from them $Y$ and done) is fitted on the A-problems of every setting but one, and tested on the B-problems of the setting left out. Each setting is left out in turn.

Changed on 2026-11-30 for Pablo's objectives (§1.5):
- **The chain rule as well as the product.** Pablo's request, §5.1 (c). Until then, Phase 2 would have kept only Phase 1's best combination, which on B was the product. Now both are carried, for doomed and for done, together with §5.1's test of whether conditioning on $S$ helps the wrong detector, at every setting left out. $F \mid S$ is fitted only in the main configuration of M2 and M5, not in the ablations. That adds about 10–25% to Phase 2's CPU time (a guess; §13).
- **Both probabilities on every task, Sudoku included.** The report's §11 proposed settling only on Sudoku, because at $T = 1$ only about 10 puzzles per chunk end wrong. Other settings may have more, and the policy needs $\hat P(F)$ at every setting.
  - Count the wrong problems per setting first, together with H19's recount.
  - Report that count with every result.
  - Where one Sudoku setting has too few, pool settings for the fit, but still score the setting left out.
- **Calibrated on the setting left out.** A fixed policy threshold transfers to a new $N$ or $T$ only if the probabilities do. So, for each setting left out:
  - the log-loss, Brier score and reliability curves of $\hat P(S)$, $\hat P(F)$ and the joint probabilities (doomed, done), per pass bin;
  - the stopping, give-up and done rules with their $\lambda$ chosen on the other settings' out-of-fold predictions, applied unchanged;
  - the setting's share of wrong problems against the mean $\hat P(F)$. That share moves with $N$ and $T$, and in Phase 1 a shift on GSM8K, from 51% wrong on A to 42% on B, already moved the thresholds (report §6–§7).
- **Folds grouped by problem across settings.** Chunk A0 holds the same problems at every setting, so the inner cross-validation groups the rows by problem, not by recording. Otherwise a problem's passes at one setting would validate its fit at another.
- **Conditioning on $N$ and $T$ that can change the slopes.** In M2, $\ln N$ and $T$ as main effects only move the intercept. Yet a confidence feature's scale shifts with $T$ by construction. So M2 also gets coefficients linear in them, $\beta_j(u) + \gamma_j\,T + \delta_j \ln N$ (ridge on the $\gamma_j$ and $\delta_j$ too). This is compared with the $T$-free confidence features (§3) and with M5, which finds such interactions itself.

**Added after the planned fits (2026-11-30), so post hoc.** With $T = 0.1$ left out, M2 extrapolated linearly in inputs far outside their training range: at $T = 0.1$ the tempered entropy reaches the float floor and most TV are exactly 0, up to 2,775 standard deviations from the training rows. Two configurations test the remedy: `clip` (M2 with every input clipped to its range on the training rows) and `robust` (the confidence features without $T$ of §3, no $\ln N$ or $T$, and for M2 the inputs clipped), fitted for every family, with $F \mid S$ for `robust`. Their B numbers are optimistic, since they were defined after the held-out results were seen; they are a hypothesis for the next data.

**5.4 Point 3, across $N$.** Every $N$ is left out in turn, including the smallest and the largest (extrapolation).
- **References:**
  - a model fitted at that $N$ only, on its A-problems: the ceiling;
  - the Phase-1 model of the base $N$, applied as it is with no conditioning: the floor.
- **Ablations:**
  - $\ln N$ in or out;
  - the clock: $s$ only, $t$ only, or both;
  - change per pass against change per unit $t$.
- **Weights:** each run counts once in the fit (its rows weighted by one over their number), so the long runs do not dominate.

**5.5 Point 4, across $T$.** The same, leaving out each $T$ at the $N$ of the $T$ column. Ablations: $T$ in or out; confidence features with and without $T$.

**5.6 Point 5, across $N$ and $T$.** All runs of a task, with each setting left out in turn. Reported with it: how often a run that is wrong at pass $s$ is correct at pass $N$, for each setting. Does the "no correction" of §1.4 hold at other $N$ and $T$?

### Phase 3: wrong slots in doomed runs (point 6)

Pablo's aim (§1.5): in a run that has settled on a wrong answer, find which slots are wrong, so that a later policy can change their temperature or reset only them. **Phase 3 runs after Phase 2, on the tasks where the doomed detector works:** in Phase 1, Sudoku and Maze. On GSM8K it caught only a third of the doomed runs, and GSM8K has no reference per token anyway. Until 2026-11-30 this phase waited for points 1–5 to work on every task.

- **Label: a slot is wrong if it differs from the nearest correct answer.** These are the slots that would have to change.
  - **Sudoku:** the solution is unique, so the wrong slots are the blank cells with $Y_s(r, c) \ne X(r, c)$ (NOTATION.md §5, item 7).
  - **Maze:** any shortest path is correct (item 8), so the labelled path $X$ is the wrong reference: every maze checked has another shortest path. The nearest correct grid is the maze $M$ with the shortest path marked that differs from $Y_s$ in the fewest cells. A dynamic program over the breadth-first layers of the maze finds it, since each cell on the path adds $-1$, $0$ or $+1$ to the difference. Where several paths tie, a cell is wrong if it differs in all of them; count the ties.
  - A second target, as before: wrong now and at every later pass (not corrected).
- **Rows:** (problem, pass, slot) on a coarse pass grid, grouped by problem.
  - The model is fitted on all of A's wrong rows ($W = 1$).
  - It is scored on B's doomed rows ($Y = 1$), and on the rows that the doomed detector of Phase 1–2 flags, which are where a policy would act.
- **Across $N$ and $T$:** fitted on the Phase 2 grid too, with $\ln N$ and $T$ as features, and tested on a setting left out (§5.4–5.6). The grid also adds doomed problems: the A100 halves at $T = 1$ have only 79 doomed Sudoku puzzles and 135 mazes.
- **Per-slot features:**
  - the slot's own metrics and history;
  - Sudoku: its row, column and box, i.e. its conflicts with its peers in the current grid, its peers' entropy, and how many of its candidates its peers already hold;
  - Maze: whether a violation term points at the cell (item 8), and its neighbours' metrics.
- **Baseline with no model:** the grid check per slot. On Sudoku, the cells of a row, column or box with a repeated or missing digit; on Maze, the cells a violation term points at.
- **Measures:**
  - per slot: PR-AUC, and accuracy and F1 of "wrong" (wrong slots are a small share of each grid);
  - per doomed problem: the share of its wrong slots that are flagged, against the number of slots flagged, as a curve. This is how much of the error a reset of the flagged slots would cover, and at what size.
- **Token settling,** label-free on all three tasks: will this slot's argmax change again before pass $N$? This is the analogue that needs no reference, and the only per-slot target on GSM8K.

## 6. Evaluation

Everything here is fixed before any model is fitted.

**Split:**
- A is used for every fit and every choice: 5-fold `StratifiedGroupKFold` by problem, stratified on $F$;
- B is touched once, at the end;
- the final models are refitted on all of A, and the thresholds $\lambda$ and calibrators come from A's out-of-fold predictions. Check: the mean of the 5 fold models gives the same B results, within noise.

**Settled, as a stopping rule** (the measure of O14):
- stop problem $i$ after the first pass with $\hat P(S_i(s)) \ge \lambda$, with $\lambda$ chosen on A to stop 100%, and separately 95%, of the problems settled at the fewest mean NFE;
- on B: the share stopped settled (Wilson interval), the mean NFE and the passes run after settling (bootstrap), against M0 and against the oracle (each problem stopped at $s^\star_i$);
- the sweep is `settle.py`'s exact one (`events`, `sweep`), on the score $q = -\operatorname{logit}\hat P$, so the old and new rules go through the same code;
- also the whole curve: settled share against mean NFE.

**Class imbalance** (Pablo, 2026-11-30). Every accuracy is reported beside the F1 of the rarer class, with its precision and recall, and every AUROC beside the PR-AUC. The rarer class is "wrong" for $F$, $Y$ and the slots, and "unsettled" for $S$. Never flagging, for example, has 96.2% accuracy on Sudoku's B and an F1 of 0. Where a base rate differs between halves or settings, it is reported next to the F1, which depends on it.

**Ends wrong, as a detector** (the measure of O12): on B, the accuracy, balanced accuracy and F1 at every pass, and the AUROC and PR-AUC per pass. The thresholds are chosen on A for accuracy as in O12, and separately for F1 (a third criterion beside `detect.py`'s accuracy and balanced accuracy, added in this study's code without changing `old/`). Compared with M0, with never flagging, and with the grid check of §1.4.

**Doomed, as a give-up rule:**
- give up on problem $i$ at the first pass with $\hat P(Y_i(s)) \ge \lambda_Y$, with $\lambda_Y$ chosen on A so that at most 1% (and, separately, none) of the problems that end correct are given up;
- on B: the share of the problems that end wrong that are given up, the pass at which they are, the NFE saved, and the problems lost that would have ended correct;
- the same counts per problem as precision (caught over given up), recall (caught over ending wrong) and F1;
- also the selective accuracy against coverage, with no answer given on the given-up problems;
- with a second seed (optional, §2.2): the accuracy against the total NFE when a given-up run restarts from the other seed's run.

**Done, as a stop-and-answer rule** (the first branch of Pablo's policy, §1.5, §5.2):
- stop problem $i$ and decode its argmax at the first pass with $\hat P(\text{done}_i(s)) \ge \lambda_D$;
- $\lambda_D$ is chosen on A as the smallest threshold whose stops are wrong at the stop for at most 1% (and, separately, none) of A's problems;
- on B:
  - the share of the problems that end correct that are stopped, and at which pass (NFE);
  - the stops on a wrong answer, split into two kinds. A run on its way loses accuracy. A doomed run loses no accuracy, but the policy loses its chance to intervene;
  - precision, recall and F1 of the stops, against the stop on $\hat P(S)$ alone (which stops doomed runs too) and against the oracle (each problem that ends correct stopped at $s^\star_i$).

**The two branches together:** both rules run at once, and the first to fire decides. On B, each problem gets one outcome: stopped as done, flagged as doomed, or run to pass $N$. A table crosses these outcomes with the true outcome (ends correct or wrong), and reports the mean NFE and the accuracy of the answers given.

**Row-level diagnostics:**
- per pass bin ($s$ = 1, 2, 3–4, 5–8, 9–16, 17–64, 65–$N$), and pooled with each problem counted once: log-loss, Brier score, PR-AUC, ROC-AUC, reliability curves;
- the number of positives per half and bin is reported with them (for example, 34 Sudoku puzzles end wrong in B).

**Comparisons,** on the same problems of B:
- paired bootstrap over problems (10,000 draws) for differences in NFE, accuracy and log-loss;
- the exact McNemar test for per-problem outcomes (settled or not, flagged or not).

## 7. Overfitting and correlated signals

- **The samples are problems, not rows.** Consecutive passes of a run are near-duplicates. So: no random row split anywhere; no early stopping on random rows; no feature that uses later passes (a centred window, a run's final or largest value).
- **A pass grid for fitting:**
  - every pass up to 16, then 8 per octave, and pass $N$: 48 passes at $N = 256$, 56 at $N = 512$;
  - it keeps each problem's weight fixed, spends the fit where settling happens, and makes `min_samples_leaf` mean several problems;
  - predictions and every metric use all passes. Ablation: all passes, weighted $1/s$.
- **Small models first.** M1 and M3 show what one or two signals do. A bigger model is used only if it beats them on A's folds.
- **Correlated signals.** Per slot, entropy, log-gap, surprisal and margin are nearly monotone functions of each other (JS and TV have a rank correlation of 0.998–0.9998, NOTATION.md §5). A single coefficient or importance therefore means little. Hence:
  - ridge, not lasso, which picks one feature of a correlated set at random;
  - importance by groups: refit without each group (C, D, H, V, Z) on A's folds, and with the groups added one at a time. It is reported as the change in the stopping rule's NFE and in the log-loss, with the spread over folds;
  - no per-feature coefficient, impurity or permutation importance is read inside a group. The within-group correlations are shown once, as context.

## 8. Report and figures

`learned_detection.ipynb` is built and executed like the earlier reports, with its builder and text in `dev/`. It opens with the question, the short answer, a results table and numbered findings with three or four key figures; the details follow.

1. Settled, on B: settled share against mean NFE for M0–M5 and each task, with the 95% and 100% rules and the oracle marked.
2. Ends wrong, on B: accuracy and AUROC per pass, against M0, never flagging and the grid check.
3. Doomed, on B: the give-up rule. Problems that end wrong and are given up, against problems that end correct and are given up, and when. Then the same for the done rule, and the two branches together (§6).
4. M1's implied thresholds $\theta(s)$ against the old per-pass and 2-parameter thresholds, per task.
5. M4's shapes: each signal's contribution against the signal, at a few passes.
6. Reliability curves and the group ablations.
7. Phase 2:
   - the stopping NFE and the detector accuracy for each setting left out, with the per-setting and unconditioned references;
   - the check of the clocks, $s$ against $t$;
   - the share of wrong runs that are corrected, per setting.
8. Phase 3: per doomed problem, the share of wrong slots flagged against the number flagged, for the model and the grid check.

## 9. Hypotheses

To add to the research plan:

| ID | Hypothesis | Status at planning |
|---|---|---|
| H18 | (Pablo's) A classifier on several per-pass signals, conditioned on the pass (a logistic regression with coefficients that vary in time, or shallow boosted trees), separates settled from unsettled and right from wrong better than a threshold on one signal, on held-out problems of the same task, $N$ and $T$. As a stopping rule, it stops the same share of B settled (100%, 95%) at fewer mean NFE than O14's rules. As a detector, it flags the problems that end wrong more accurately, pass by pass, than O12's per-pass threshold. | open |
| H19 | *(proposed)* LAW does not correct a wrong answer: a run whose argmax decode ends wrong is wrong at every pass. Then "wrong and not corrected" equals "ends wrong" at every pass, and Pablo's points 1 and 2 target the same label. | supported by the halves' labels (§1.4): 229 of 235 GSM8K problems, all 74 Sudoku puzzles and 136 of 137 mazes that end wrong are wrong from pass 1. Open at other $N$ and $T$ (§5.6) |
| H20 | *(proposed)* Early in a run the clock is the pass count; late in the run it is closer to $t$. The median settling pass and the change per pass at passes 2–8 do not depend on $N$, while the latest settling passes grow with $N$. A model given $\ln s$, $t_s$ and change per pass generalizes to an $N$ left out; one given $t_s$ alone does not. | open; first look on three small sets (§2.2) |

## 10. Choices to confirm with Pablo

| Choice | Made here | Alternative |
|---|---|---|
| Settling | of the correctness (his definition, O14) | of the decoded answer: stricter, a wrong answer that changes counts as unsettled |
| Labels' decoder | argmax | $\eta_{\mathrm{raw}}$, the answer the lab scores (Maze settles late under it) |
| "Wrong" in point 1 | $F_i$, ends wrong (O12's label; equal to $W$ once settled) | $W_i(s)$, wrong now |
| Final target | $Y = S\,W$: wrong at every pass from $s$ to $N$ | $W\,F$: wrong now and at $N$ (differs on 0–4 problems per half) |
| Test set | B of the earlier split, untouched until the end | grouped cross-validation over A and B together: twice the data, but no direct comparison with O12 and O14 |
| Passes in the fit | the grid of §7 | all passes, weighted $1/s$ (an ablation either way) |
| Phase 2 | the grid of §2.2, after Phase 1 (on the A100: about 0.8 allocated GPU-hours, 0.2–0.6 CHF, §2.3) | recorded in the same job as Phase 1, before its analysis (proposed 2026-11-29: about 10 more minutes on the `a100-fast` node, and no second queue wait); GSM8K reduced to $N$ = 64 and 128 at $T = 0.1$; or GSM8K at $N = 128$, $T = 1$ added, a setting on neither axis; Sudoku also on the 74 puzzles that end wrong in the halves (their A100 count may differ), with weights in the metrics |
| Its recordings | `data/recordings/`, not in the dashboard | `raw_data/`, in the dashboard |
| Restart policy | not run; selective accuracy only | a second seed of half B (`--phase seed2`; on the A100 about 0.6 allocated GPU-hours, 0.1–0.5 CHF) |
| Point 6 | (2026-11-30, for Pablo's objective of §1.5) the wrong slots of doomed runs, on Sudoku and Maze, with "wrong" meaning different from the nearest correct answer (Phase 3), plus token settling on all tasks | Sudoku cells only (the plan until 2026-11-30); or Maze cells against the labelled path, which is wrong for any maze solved by another shortest path |

## 11. What changed from Claude Chat's brief

Pablo's brief to Claude Chat, and the prompt it wrote back, are the source of most of §3–§7. That prompt did not know the repo, so some of its parts were checked against the code and the recordings and changed.

**Kept as it was:**
- the spline logistic regression with ridge;
- shallow boosted trees with monotone constraints, and early stopping off;
- calibration before multiplying probabilities, and no class weights;
- the AND, product and chain-rule combinations, and the joint and 4-class models;
- grouped cross-validation by problem, with leave-one-$N$/$T$-out including the extremes;
- results per pass bin, and group ablations instead of per-feature importances;
- bootstrap intervals and the number of positives per setting;
- no new runs without approval.

**Changed:**

| Brief | Here | Why |
|---|---|---|
| Settled = the answer stops changing | the correctness stops changing | Pablo's definition since 2026-11-24 (O14). For "not corrected", a wrong answer that turns into another wrong one has settled |
| Report $Y_{\text{frozen}}$ and $Y_{\text{doomed}}$ | $Y$, with the other as a check | with settling by correctness they differ on 0–4 problems per half (§1.3) |
| Decode the argmax at every step and score it | already recorded | `decodes.jsonl` holds both decoders, scored, at every pass |
| Divide JS by $\Delta t$ | both clocks, change per pass; per unit $t$ only as an ablation | early in the run, the change per pass does not depend on $N$ (§2.2); JS also scales like a squared step, TV like a step |
| Spline in $t$, with 4–6 knots | in $\ln s$, knots at $s$ = 1, 2, 4, 8, 16, 64, $N$ | settling happens in the first few of 256–512 passes |
| `min_samples_leaf` in the hundreds | the same, on a pass grid | on all passes, a leaf of a few hundred rows can be the late passes of a single problem |
| An EBM (`interpret`) | M4: boosting with one feature and the clock per tree | `interpret` is not installed; scikit-learn gives the same additive shapes |
| Grouped cross-validation over all problems | cross-validation inside A, with B held out | B's numbers then compare with O12 and O14 |
| Early exit judged by accuracy | judged by settled stops | the criterion of O14 |
| Restart from another seed | optional | no problem of the halves has a second seed |
| Untempered features "if logits are available" | the logit gap is exact, and so is the untempered entropy of Sudoku and Maze | no logits are stored, but these follow from what is |
| Sanity check: the final entropy of right and wrong runs | already known | O12 has the AUROC at every pass |
| Task checkers as features | group V, with and without | the violations are recorded at every pass. On Sudoku and Maze they make "wrong now" exact, which leaves only whether a wrong grid gets fixed |
| Point 6 on every task | Sudoku, plus token settling | GSM8K has no reference per token, and a maze has more than one shortest path |
| A markdown summary | a notebook | Pablo's request |

## 12. Procedure

0. **Recordings, on sciCORE** (§2.3; AGENT_DOCUMENTATION.md §10). Ask Pablo to confirm the job, with its estimated GPU-hours and cost and the phases it records (Phase 1 alone, or 1 + 2, or with seed2: §10). Check the start with `sbatch --test-only`, then submit `scripts/scicore/queue.sbatch experiments_pablo/learned_detection/run_recordings.py --run --phase <...>`. Record the job in the notebook, with its `sacct` cost and the queue's summary, and recount §1.4 on the A100 halves (§5.0).
1. **Features.** Write `features.py`: the labels and features of every recording of the halves, cached, with the checks of §5.0. Add a notebook entry.
2. **Models.** Write `models.py` and `evaluate.py`. Reproduce M0 first. Then fit M0–M5 for $S$ and $F$ on A (inner cross-validation), the combinations (a)–(e) and the ablations, in the background.
3. **Test on B, once.** Write Phase 1's part of the report, a notebook entry, and the updates to the plan (O16, H18, H19).
   - **3b** (added 2026-11-30, §1.5): add to Phase 1's report and `SUMMARY.md` the F1, precision and recall beside every accuracy, the PR-AUC beside every AUROC, the F1-chosen detector thresholds, the done rule, the two branches together (§6), and the test of whether conditioning on $S$ helps the wrong detector (§5.1 (c)). Use the saved predictions on B and the out-of-fold predictions on A. Nothing is refitted, and every threshold comes from A, so B still chooses nothing. **Done 2026-11-30** (`evaluate.py --step 3b`, job 35012649; it also found and fixed a bug in Phase 1's AND, which had kept the pair with the most passes run).
4. **Show Pablo**, and decide Phase 2 with him (§10). Done 2026-11-30: continue with Phase 2 as changed in §1.5, then Phase 3.
5. **Phase 2:**
   - `run_recordings.py` is written, and its pilot passed on 2026-11-29 (§2.3): same $z$ across $T$ in 20/20 pairs;
   - record the grid with `--phase 2`, unless it was recorded with Phase 1 (step 0): about 0.8 allocated GPU-hours, with notebook entries at the start and the end;
   - check on the grid's recordings that each chunk starts from the same $z$ at every $N$ and $T$ (`step0.npz`), and the clocks of §2.2;
   - analyse points 3–5, write their part of the report, and update H20. **Done 2026-11-30:** `phase2.py` and `evaluate2.py`, jobs 35012976 (1,210 planned fits), 35016298 and 35016468 (472 post-hoc fits and the evaluation); Part II of the report.
6. **Phase 3,** after Phase 2, on Sudoku and Maze (§5, Phase 3). **Done 2026-11-30:** `phase3.py`, jobs 35018433 (per-slot tables), 35018899 (58 fits and the evaluation); Part III of the report. The fit units: a logistic regression and boosted trees, for wrong slots and not corrected at the base setting, wrong slots with each grid setting left out, and token settling on all three tasks.
7. **Bookkeeping:** a `README.md` for this folder; the study lists in `experiments_pablo/AGENTS.md`, `experiments_pablo/README.md` and the root `AGENTS.md`; the research plan.

## 13. Estimate

Revised 2026-11-29 for sciCORE. The recordings are measured (§2.3); the analysis is a rough guess, since its code does not exist yet.

**Recordings, on the A100s** (§2.3; a simulation of the queue on the 4-GPU `a100-fast` node from measured costs, conservative):
- Phase 1, 24 recordings: about 20 min, 1.2–1.4 GPU-hours and 40–45 CPU-hours allocated;
- Phases 1 + 2, 80 recordings: about 30 min, 1.9–2.2 GPU-hours, 60–70 CPU-hours;
- with seed2, 92: about 35–40 min, 2.4–2.8 GPU-hours, 80–90 CPU-hours.

**Analysis, in CPU jobs** (partition `scicore`; allocated CPU-hours = CPUs × wall time):
- **Phase 1:**
  - features: about 1 min per recording on one core, like `settle.py`'s signal cache; 24 recordings in about 5 min on 8 processes;
  - fits: the pass grid gives A 12k rows (GSM8K), 28k (Maze) and 56k (Sudoku). A boosted model takes seconds, and the spline model (about 35 × 9 columns) tens of seconds;
  - all fits together, the inner cross-validation of every model, target and ablation: about 1–3 h on Pablo's 16 threads, so a 32-CPU job of 1–3 h, 30–100 CPU-hours;
  - report: about 10 min.
- **Phase 2:** the same analysis on about three times as many rows: a 32-CPU job of 3–8 h, 100–250 CPU-hours. After Phase 1, the report's §11 revised this to 50–150 CPU-hours. Carrying the chain rule's $F \mid S$ (Pablo, 2026-11-30) adds about 10–25%, so 55–190 CPU-hours: at most about 0.08 CHF more at the internal rate, or 0.3 at the external one.
- **Phase 3,** on Sudoku and Maze, the halves and the grid: rows are (problem, pass, slot), so 81 (Sudoku) to 400 (Maze) times more per pass than Phase 1's, on the wrong rows only; perhaps 50–200 CPU-hours (a guess, revised 2026-11-30).

**In all** (the analysis's share is the uncertain part):
- 2.0–2.8 GPU-hours;
- 250–550 CPU-hours, those of the GPU jobs included;
- about 1–2 CHF at the internal rate and 4–7 CHF at the external academic one, against the team's cap of 100 CHF;
- compute wall time about 0.5 h on the GPUs and 5–15 h on CPUs, not counting the queues' waits or writing the code.

The setup and smoke jobs of 2026-11-29 used 0.92 GPU-hours and 42 CPU-hours (0.27 CHF internal, 1.07 external; notebook).

**Disk:** about 16 GB of recordings (Phase 1 11 GB, the grid 5.3 GB, seed2 5.5 GB) and 0.3–1 GB of features.

## 14. Files

| Path | What | In git |
|---|---|---|
| `PLAN.md` | This plan | yes |
| `features.py` | Labels and features per (problem, pass), cached | yes |
| `models.py` | M0–M5, the grouped cross-validation, calibration, the combinations (a)–(e) (Phase 1) | yes |
| `evaluate.py` | The stopping and give-up rules, detector accuracy, metrics per pass bin, bootstrap and paired tests (Phase 1); `--step 3b` (§12) | yes |
| `rules.py` | The rules on sets of runs of different $N$ (stop, give-up, done, AND, both branches, detector thresholds), for step 3b and Phase 2 | yes |
| `phase2.py`, `evaluate2.py` | Phase 2: the leave-one-setting-out fits and their test (§5.3–5.6) | yes |
| `phase3.py` | Phase 3: per-slot labels (the nearest correct grid on Maze), features, fits and evaluation (§5, Phase 3) | yes |
| `run_recordings.py` | The queue of every recording of the study, Phase 1's (the halves, again on the A100), the grid and seed2's; written and tested 2026-11-29 (§2.2, §2.3) | yes |
| `learned_detection.ipynb` | The report (to write) | yes |
| `dev/` | The report's builder and its text, and the checks of §5.0 | no |
| `data/` | `recordings/` (every recording of the study, §2.1–§2.3), `queue.log`, `STOP` (stops the queue), `pilot/` (the queue's pilot of 2026-11-29: 56 tiny recordings, 56 MB, deletable), `features/` and `fits/` | no |
| `old/settle_detection/`, `old/wrong_detection/` | The two threshold studies (O14, O12), moved here on 2026-11-29 with only their paths changed. Their reports re-execute from here with identical text outputs. Their `data/` (the 24 recordings, 11 GB) and `dev/` came along | yes, except their `data/` and `dev/` |
