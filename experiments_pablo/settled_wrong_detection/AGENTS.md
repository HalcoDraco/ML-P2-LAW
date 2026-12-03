# settled_wrong_detection/: brief for agents

Pablo's study, started 2026-12-03. **It replaces [`../learned_detection/`](../learned_detection/)**, because Pablo does not like how that study was done. Read this file first whenever you work in this folder. The repo's rules ([../../AGENTS.md](../../AGENTS.md)) and Pablo's ([../AGENTS.md](../AGENTS.md): notebook, plan, clusters) still apply.

**Wording.** In this repo a *pass* is one pass of $f_\theta$ during sampling. When Pablo asks to work "pass by pass", he means **stage by stage**. This file says *stage* to avoid the clash.

## What Pablo wants to know

At each pass $s$ of a LAW run, from what is visible while sampling:

1. **When to stop doing passes, or to intervene on them** (goal 2), because either:
   1. the answer is **already correct**, or
   2. the answer is **wrong, and more passes will not correct it**: it has settled on a wrong answer, or it loops over wrong answers.
2. **When the answer is wrong and more passes will not correct it** (1.2), so that he can act on it: raise $T$, or reset the whole problem.
3. *Optional, ideally:* the same as 2, per slot. **Which slots** to target, raising $T$ or resetting only those slots.

## What the study must deliver

- **A selected method and its models** for goals 1–3, chosen by comparing several ways of making the predictions and of combining them.
- **The method must be reusable on a new task.** To use LAW on a new task, Pablo takes the method, fits its models on a handful of runs of that task (maybe from its training set), and predicts goals 1–3 there. Judge every choice by this use.
- Pablo's [SKETCH.md](SKETCH.md) lists what he wants to try: targets, models, ways to combine them, and the protocol. It may contain logic or statistical errors and is not final.

## How to work

- **Stage by stage, under Pablo's control.** For each stage:
  1. Propose it: what is tested, how, on which data, and what it costs.
  2. Wait for his approval.
  3. Do exactly that, report, and stop.

  Do not start the next stage without his approval. The same holds for adding a model, a target or a setting, and for changing a choice of the sketch. He must always know what is being tested and done.
- **Messages and reports to Pablo are short, visual, schematic and concise.** Lead with the answer. Use tables, small figures and one line per point. Leave out long prose and side material unless he asks for it.
- **Files written for agents can be more extensive**: this brief, reviews, plans, code docs. Put the detail there, not in messages to him.
- **Errors in the sketch:** say what is wrong and why, concisely, propose a fix, and wait for his decision. Never fix his sketch silently. Edit `SKETCH.md` only when he asks, with minimal changes, and list each change to him.
- Record every stage, run and decision in [../RESEARCH_NOTEBOOK.md](../RESEARCH_NOTEBOOK.md).

## Files

| File | What |
|---|---|
| `AGENTS.md` | This brief: Pablo's goals and how to work. `CLAUDE.md` imports it |
| `SKETCH.md` | Pablo's sketch. His file |
| `SKETCH_REVIEW.md` | Review of the sketch (2026-12-03): the problems found, their evidence, the fixes proposed and Pablo's decisions |

## Stages

One row per stage, added when Pablo approves the stage.

| Stage | What | Status |
|---|---|---|
| 0 | Review of `SKETCH.md` → `SKETCH_REVIEW.md` | Done 2026-12-03; Pablo's decisions pending |
