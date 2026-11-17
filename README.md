# ML-P2-LAW

Our team's repo for the LAW research project with the lab (paper: [*Loopholing All the Way: Language Modeling with pure Self-Conditioning*](https://arxiv.org/abs/2610.30068)). Everything we write goes here: code, notebooks, notes and results.

## Goal

**Find out when to stop reasoning in the LAW model.** LAW refines a continuous state for a fixed number of steps and turns it into tokens only after the last one. We want to know when that refinement can stop without losing accuracy, judging from signals visible during sampling: how confident the model is, how much its prediction still changes between steps, and whether the answer has stopped changing. Stopping early saves compute and can keep a correct answer from being overwritten. The papers in `related_work/` (Prophet, SchED, *Time Is a Feature*) ask the same question for other diffusion language models; we borrow their ideas. [AGENTS.md](AGENTS.md#research-objective) has the details.

## What's in here

| Folder | What it is | Can we edit it? |
|---|---|---|
| `hf/law/` | The lab's main [Hugging Face repo](https://huggingface.co/nadjushenka12/law): OWT and TinyGSM checkpoints, plus READMEs describing each run | No, read-only |
| `hf/LAW-cs433/` | The lab's [Hugging Face repo for hard Sudoku and Maze](https://huggingface.co/aerdna/LAW-cs433): 3 Sudoku and 4 Maze checkpoints, with their configs | No, read-only |
| `github/law/` | The lab's [code](https://github.com/ilievanadezhda/law): training, sampling and evaluation | No, read-only |
| `checkpoints/` | Checkpoints you download (created on demand, never committed) | Local only |
| `scripts/lab.sh` | Helper script for the lab folders | Yes |
| `related_work/` | PDFs of the related papers and a diagram comparing the samplers | Yes |
| Anything else | Our own work | Yes, commit and push freely |

## How the lab folders work

`github/law/` and every folder in `hf/` are **git submodules**: the lab's repos, nested inside ours. Our repo doesn't store their files, only which version of each we're using. Everyone on the team therefore gets exactly the same version. When the lab updates their repos, we choose when to move to the new version.

We can't push to the lab's repos, and pushing from these folders is disabled. **Don't edit files inside them**, because changes there can't be committed to our repo. To modify the lab's code, copy it into one of our own folders and edit the copy.

**The checkpoints aren't in git.** The `.ckpt` files under `hf/` are small placeholder files. The real ones in `hf/law/` are about 2.5 GB each, about 249 GB for all 99, which is far too big for GitHub. Download only the ones you need (see below).

**The lab uses more than one Hugging Face repo.** Each one gets its own folder in `hf/`. When the lab puts checkpoints in a new repo, add it with `scripts/lab.sh add <owner>/<name>` (it becomes `hf/<name>`), then commit `.gitmodules` and the new folder on their own.

## Getting started

```bash
git clone git@github.com:HalcoDraco/ML-P2-LAW.git
cd ML-P2-LAW
scripts/lab.sh init               # fetches every lab repo (a few MB, no checkpoints)
pipx install huggingface_hub      # the `hf` CLI, needed by `scripts/lab.sh download`
```

Use a plain `git clone`, without `--recurse-submodules`, and let `init` do the rest. If you have git-lfs installed, a recursive clone may start downloading all 249 GB.

On Debian/Ubuntu, a plain `pip install -U huggingface_hub` fails with `externally-managed-environment` (PEP 668): the system Python does not accept pip packages. Use `pipx` (`sudo apt install pipx`), or a virtual environment. Pablo's experiments have their own venv and download script, which need neither: see [experiments_pablo/README.md](experiments_pablo/README.md).

## Everyday use

**Download checkpoints.** Use the same path as in `hf/law/`. Files go to `checkpoints/<that path>`. For another lab repo `hf/<name>`, add `--repo <name>`; its files go to `checkpoints/<name>/<that path>`.

```bash
scripts/lab.sh download owt/baselines/ar-400000.ckpt
scripts/lab.sh download --include "tinygsm/pretrain/lddm/**"
scripts/lab.sh download --repo LAW-cs433 seed1/81-15385.ckpt
```

**Run the lab's scripts.** By default they read and write inside `github/law/`, so point them at our folders instead. Use absolute paths, because the scripts change directory.

```bash
CKPT_PATH=$PWD/checkpoints/owt/baselines/ar-400000.ckpt \
OUTPUT_DIR=$PWD/eval_runs/owt/baselines/ar \
CACHE_DIR=$PWD/data_cache \
  github/law/scripts/sample/owt/baselines/ar.sh
```

**Get the lab's updates.** This shows the new commits and changed files in each lab repo. Then commit the new versions so the whole team moves to them:

```bash
scripts/lab.sh update
git add <the folders it lists> && git commit -m "Bump lab repos" && git push
```

When a teammate has bumped the versions, a normal `git pull` moves your lab folders too (`init` turns this on).

## Rules

- Never commit checkpoints or other large files. GitHub rejects anything over 100 MB, and `.gitignore` already blocks the usual checkpoint formats, `checkpoints/` and `data_cache/`.
- Don't edit anything inside `hf/` or `github/law/`.
- Bump the lab versions in a commit of their own. That way it's clear when results changed because the lab's code or checkpoints changed.
