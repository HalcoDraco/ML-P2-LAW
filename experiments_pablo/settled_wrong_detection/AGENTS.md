# settled_wrong_detection/: brief for agents

Pablo's study, started 2026-12-03. **It replaces [`../learned_detection/`](../learned_detection/)**, because Pablo does not like how that study was done. Read this file first whenever you work in this folder, then [SKETCH.md](SKETCH.md), the design. The repo's rules ([../../AGENTS.md](../../AGENTS.md)) and Pablo's ([../AGENTS.md](../AGENTS.md): notebook, plan, clusters) still apply.

**Wording.**
- In this repo a *pass* is one pass of $f_\theta$ during sampling. When Pablo asks to work "pass by pass", he means **stage by stage**, through the stages listed at the end of this file.
- **Use terms Pablo has already used or agreed on.** Use plain descriptions in messages and reports for labels that appear only in the sketch, notation or instructions for agents. If a label is needed, define it in plain words the first time it appears.
- In messages, name a stage by its number and its name ("stage 3, first recordings"), and describe anything else by what it is.
- Never invent a label for Pablo's reports.
- Why: on 2026-12-03 Pablo did not know what "stage 1" meant, because the list had not been shown to him.

## What Pablo wants to know

At each pass $s$ of a LAW run, from what is visible while sampling:

1. **When to stop doing passes, or to intervene on them** (goal 2), because either:
   1. the answer is **already correct**, or
   2. the answer is **wrong, and more passes will not correct it**: it has settled on a wrong answer, or it loops over wrong answers.
2. **When the answer is wrong and more passes will not correct it** (1.2), so that he can act on it: raise $T$, or reset the whole problem.
3. *Optional, ideally:* the same as 2, per slot. **Which slots** to target, raising $T$ or resetting only those slots.

## What the study must deliver

- **A good method and its models for goals 1 and 2, soon.** It need not be the optimum. Pablo wants it so that he can start thinking about how to act on wrong runs (2026-12-03).
- **The model is chosen by comparing** several ways of making the predictions and combining them, as `SKETCH.md` lays out: two heads, $W$ (wrong now) and $F$ (ends wrong), each from the best route.
- **Inputs come only from the model itself:** its predictions $\hat p$, its hidden states, the clock, $N$ and $T$. Never use an external check (a solver, a verifier, running the program, grid rules): that would be cheating.
- **Not used on a new task for now** (2026-12-03). Fitting on a handful of runs of a new task is a later aim, and this study does not test it.
- **At the end, show ROC curves** of the chosen model's predictions, one per head, on B, with the operating points. Pablo reads ROC curves directly.
- **Thresholds: few false positives,** even at large $N$. Pablo prefers false negatives, which a later pass can catch, to stopping or acting on runs that should go on. A per-pass rate must not add up over the passes of a long run.

## How to work

- **Pablo opens a new chat for each stage.** Start by reading this file, `SKETCH.md`, the current research plan and the latest notebook entries for the study. Before ending a stage, record the relevant decisions, commands, checks, output locations and remaining work in the Markdown files. The next chat should be able to continue from those files alone.
- **Pablo makes all Git commits himself.** Leave the work for him to commit.
- **Stage by stage, under Pablo's control.** For each stage:
  1. Propose it: what is tested, how, on which data, and what it costs.
  2. Wait for his approval.
  3. Do exactly that, report, and stop.

  Do not start the next stage without his approval. The same holds for adding a model, a target or a setting, and for changing a choice of the sketch. He must always know what is being tested and done.
- **Messages and reports to Pablo are short, visual, schematic and concise.** Lead with the answer. Use tables, small figures and one line per point. Leave out long prose and side material unless he asks for it.
- **Pablo answers at a high level** and does not read long documents. Decide the details yourself in line with his goals, and list each decision to him in one line.
- **Files written for agents can be more extensive**: this brief, plans, code docs. Put the detail there, not in messages to him.
- **Errors in the sketch:** say what is wrong and why, concisely, propose a fix, and wait for his decision. Never fix his sketch silently. Edit `SKETCH.md` only when he asks, with minimal changes, and list each change to him.
- Record every stage, run and decision in [../RESEARCH_NOTEBOOK.md](../RESEARCH_NOTEBOOK.md). On sciCORE, follow Pablo's cluster rules: no job without his confirmation, with its GPU-hours and cost.

## Files

| File | What |
|---|---|
| `AGENTS.md` | This brief: Pablo's goals, his preferences, how to work, the stages. `CLAUDE.md` imports it |
| `SKETCH.md` | The design: targets, decision rule, thresholds, models, data, protocol. Pablo's file, updated on 2026-12-03 with his decisions on the agent's review (notebook 2026-12-03 13:31) |
| `data/` | Git-ignored recordings and fits on sciCORE, including ≈ 40 GB of per-slot $h^{(k)}$ and the recordings' metrics |
| `run_recordings.py` | Lists and queues the 69 recordings from the sketch |
| `hidden_states.py` | Records Route A and the sample of $h^{(k)}$, or applies Route B's per-slot models and checks the repeated trajectory |
| `features.py` | Pass grid, labels $W$ and $F$, per-slot and pooled signals |
| `test_stage1.py` | Small checks on the CPU with generated data |

## Stages

On sciCORE, in this order. Each starts only when Pablo approves it, and ends with a short report to him. The 69 recordings are those of `SKETCH.md` "Data" (Sudoku 22, Maze 22, GSM8K 25; a recording is one chunk of problems at one setting, and a run one problem of it). Costs are rough; a job's request gives its own.

| Stage | What | Where | Rough cost |
|---|---|---|---|
| 0 | Review of the sketch, Pablo's decisions, sketch updated | here | done 2026-12-03 |
| 1 | **Code.** Route A's four vectors, the sample of per-slot $h^{(k)}$, and a recorder mode that applies Route B's per-slot models while sampling. The queue covers 69 recordings. The labels $W$, $F$ and the signals are implemented. Small tests on the CPU passed | login node, no job | done 2026-12-03, none |
| 2 | **Pilot**: every recording cut to 8 problems × 8 passes, to test the code end to end and measure sizes and times | GPU job | < 0.2 GPU-h |
| 3 | **First recordings**, all 69: the signals, the correctness at every pass, Route A's four vectors and the sample of $h^{(k)}$ | GPU job | ≈ 1.5–2 GPU-h; ≈ 40 GB |
| 4 | **Route B's per-slot models**: one per fold of A and one on all of A, for each task (18) | short job, GPU or CPU | < 0.5 GPU-h |
| 5 | **Second recordings**: the 69 again, with the per-slot models applied, giving Route B's 8 features. Every run must match stage 3 exactly (checked) | GPU job | ≈ 1–1.5 GPU-h |
| 6 | **Fits on A** for heads $W$ and $F$: the signals model, Route A and its variant, Route B and Combined, chosen by cross-validation; the best route per head | CPU job | ≈ 10–30 CPU-h |
| 7 | **Thresholds**: replay the runs of A to choose $\tau_W$ and $\tau_D$ | CPU job, or with stage 6 | small |
| 8 | **Test, once**, on B and C: ROC curves of both heads; the done and doomed rules per setting; a short report | CPU job | small |

In all, about 3–4 GPU-h and a few tens of CPU-h: about 1 CHF at the internal rate, 3–5 at the external academic one.

## Status for the next chat

- **Stage 1, code, is complete.** Seven CPU tests passed. A synthetic CPU test also verified exact replay through both recording modes. The queue lists 22 Sudoku, 22 Maze and 25 GSM8K recordings in both the full and pilot plans. GPU use and Slurm cost were zero.
- **The extra GSM8K test is settled.** The queue uses the three replacements Pablo approved in the Data section of `SKETCH.md`. They occupy positions 11, 13 and 35 of the 64-question group. The five settings use seed 204. The pilot uses questions in positions 1 through 8.
- **Stage 2, pilot, starts in Pablo's next chat.** Source `scripts/scicore/env.sh`, check the pilot plan below and prepare the job for Pablo's confirmation under the sciCORE rules. The pilot records 8 problems by 8 passes for each of the 69 entries. Verify completion, measure time and output sizes and log the actual cost and the findings in the notebook.

## Recording and reading the data

On the sciCORE login node, source `scripts/scicore/env.sh` from the repo root. These commands list the full and pilot queues and run the CPU checks.

```bash
.venv/bin/python experiments_pablo/settled_wrong_detection/run_recordings.py --commands
.venv/bin/python experiments_pablo/settled_wrong_detection/run_recordings.py --pilot
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m unittest -v experiments_pablo.settled_wrong_detection.test_stage1
```

With Pablo's approval for the respective job, pass the queue script and its `--run` argument to `scripts/scicore/queue.sbatch`. Keep `--pilot` for stage 2, pilot. All 69 pilot entries keep their chunk and seed, with the original $N$ in the directory name. Each uses the first eight problems of the chunk and eight passes. The full batch sizes are 250, 125 and 32 for Sudoku, Maze and GSM8K. For stage 5, second recordings, add `--route-b <models directory>` to the queue args.

First recordings live under `data/recordings/<model>/<recording>/`, with `data/pilot/` as the parent for the pilot. They add these arrays to the ordinary trajectory data.

| File | Arrays |
|---|---|
| `route_a.npz` | `passes` is the one-based pass grid. `vectors` is float32, indexed by problem, grid pass, pooling operation and hidden dimension. `names` gives the four pooling operations in order. |
| `hidden.npy` | Only recordings of A. Memory-mapped float16 block outputs, indexed by block, packed generated slot and hidden dimension. |
| `hidden_index.npz` | `passes[i, j]` is sampled pass $j$ of problem $i$. Its generated slots are `hidden[:, offsets[4*i+j]:offsets[4*i+j+1], :]`. The four passes are sampled uniformly without replacement with the chunk seed. |
| `metrics.npz` | Adds `entropy_untempered` for every pass and generated slot, in nats. The regular argmax correctness provides the labels. |

`features.read_rows(first_recording)` gives one row per problem and grid pass with pooled signals, $W$, the run's $F$, equal total weight per run, the clock and the setting. `features.slot_signals` gives the per-slot values in `SLOT_NAMES` order. Pass 1 uses step 0 for change signals. Route A and Route B use parameter-free LayerNorm in float32 with epsilon $10^{-5}$.

The models directory for stage 5 contains `<model>.npz` for each task. `models` names the five fits `fold0` through `fold4` followed by `all`. `slot_names` gives `features.SLOT_NAMES`. Save `layer_logits` with shape `(6, K)`, `weight` with shape `(6, 4, d + 2 + len(slot_names))` and `bias` with shape `(6, 4)`. A row of `weight` reads the mixed hidden state, $\ln N$, $\ln T$ and the per-slot signals, in that order. Its output order is horizons 1, 4, 16 and ever.

Second recordings live under `data/repeats/<model>/<recording>/`. `route_b.npz` contains `vectors`, indexed by problem, grid pass, model and pooled logit. `passes`, `models` and `names` give the respective axis labels. The recorder compares hashes of the prompt, time grid, step 0, both sets of decoded tokens and all recorded prediction metrics to the first recording before writing `route_b.npz`. The first recording supplies correctness for those same decodes.
