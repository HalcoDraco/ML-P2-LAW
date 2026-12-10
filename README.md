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
| `models.toml` | The models we can run: one of the lab's sampling scripts plus a released checkpoint, with the paper's numbers | Yes |
| `scripts/` | Our tools: `lab.sh` for the lab folders, and the scripts that set up the environment, download checkpoints, run and record models, build the dashboard and share recordings | Yes |
| `shims/`, `env/` | Local patches that run the lab's code without flash-attn on a small GPU; the pinned packages of our venv | Yes |
| `dashboard/` | A static page that plots every recording. Its data (`dashboard/data/`) is built locally | Yes (`data/` is never committed) |
| `runs/` | Results of the lab's own evaluation, one folder per model | Yes |
| `AGENT_DOCUMENTATION.md`, `NOTATION.md` | Every procedure in detail; the notation and the definitions of the recorded metrics | Yes |
| `experiments_pablo/` | Pablo's research plan and notebook, and his studies (`learned_detection/`, with the earlier `settle_detection/` and `wrong_detection/` in its `old/`; `long_refinement/`; `config_sweep/`) | Pablo's |
| [BAIGES/](BAIGES/README.md) | Internal-state coordination, representation geometry and prompt-revision experiments, with compact evidence, reproducible analyses and the editable report | Yes |
| `related_work/` | PDFs of the related papers and a diagram comparing the samplers | Yes |
| `checkpoints/`, `data_cache/`, `raw_data/`, `exports/`, `.venv/`, `.cache/` | Downloaded checkpoints, datasets, recordings, archives of recordings, the Python environment and caches, created on demand | Local only, never committed |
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
scripts/setup_env.sh              # .venv: Python 3.12 and the lab's packages (needs uv)
```

Use a plain `git clone`, without `--recurse-submodules`, and let `init` do the rest. If you have git-lfs installed, a recursive clone may start downloading all 249 GB.

`setup_env.sh` creates `.venv/` with **Python 3.12**, the lab's version, using [uv](https://docs.astral.sh/uv/), and installs `env/requirements.txt` (torch 2.7.0, numpy 1.26.4, the lab's pins). The venv includes the Hugging Face CLI that `scripts/download.sh` uses. You don't need `pip install huggingface_hub`, which fails on Debian/Ubuntu anyway (`externally-managed-environment`, PEP 668). Only `scripts/lab.sh download` needs a system-wide `hf`: `pipx install huggingface_hub`.

Run every command below from the repo root.

**Only viewing the dashboard?** Run `setup_env.sh`, import a teammate's recordings ([Sharing recordings](#sharing-recordings)), then build it ([The dashboard](#the-dashboard)). That needs neither a checkpoint nor the GPU.

**On the sciCORE cluster** (Basel's A100s; Pablo's account), run `source scripts/scicore/env.sh` first in every shell and job. It keeps every cache and tool inside the repo. The cluster has no `uv`, so a copy lives in `.cache/tools/uv/`. Datasets, recordings and analyses run as Slurm jobs (`scripts/scicore/*.sbatch`), never on the login node. [AGENT_DOCUMENTATION.md §10](AGENT_DOCUMENTATION.md#10-scicore-the-a100-cluster-of-the-university-of-basel) has the setup, the measured speeds and the job scripts. Recordings made there differ from those of another GPU, so don't mix machines in one comparison.

## Models

Everything we run is a **model**: one of the lab's sampling scripts plus a checkpoint the lab released. The models are listed in [`models.toml`](models.toml), and every script takes a model name. To see them, with their task and whether their checkpoint is downloaded:

```bash
.venv/bin/python scripts/registry.py
```

| Model | Task | What |
|---|---|---|
| `gsm8k-ft50k` | GSM8K | LAW fine-tuned from Duo for 50k steps: the paper's main GSM8K result |
| `gsm8k-ft15k`, `gsm8k-scratch` | GSM8K | The same run at 15k steps; LAW trained from scratch |
| `sudoku-hard`, `sudoku-hard-seed2`, `sudoku-hard-seed3` | hard Sudoku | Three training seeds of the paper's main Sudoku run |
| `maze-hard`, `maze-hard-seed2`, `maze-hard-seed3` | Maze (20×20) | Three training seeds of the paper's main Maze run |
| `maze-hard-noreg` | Maze (20×20) | The same run without temperature regularization |

When the lab releases new checkpoints, they become new entries in `models.toml` (AGENT_DOCUMENTATION.md §4.7).

**Download a model's checkpoint:**

```bash
scripts/download.sh gsm8k-ft50k        # 2.7 GB
scripts/download.sh sudoku-hard        # 457 MB
scripts/download.sh maze-hard          # 128 MB
```

Checkpoints land in `checkpoints/`, at the same path as in `hf/law/` (`checkpoints/<name>/<path>` for another lab repo `hf/<name>`), and each download is checked against its sha256. `scripts/download.sh` also takes any file of a lab repo: `scripts/download.sh <path in hf/law>`, or `--repo LAW-cs433 <path>`. `scripts/lab.sh download` fetches the same files into the same place with a system-wide `hf`. The Sudoku puzzles and the mazes are generated, not downloaded: the first run of each task generates them once into `data_cache/` (about 13 min for Sudoku, 22 min for Maze).

## Recording a run

This runs a model and saves what it predicts after **every** step:

```bash
nvidia-smi                                   # check that the GPU is free first
.venv/bin/python scripts/record_trajectories.py gsm8k-ft50k --num-examples 32 --steps 64 --temperature 0.3
.venv/bin/python scripts/record_trajectories.py sudoku-hard --num-examples 128 --steps 256 --temperature 1
.venv/bin/python scripts/record_trajectories.py maze-hard --num-examples 16 --steps 256 --temperature 1
```

| Option | Meaning | Default |
|---|---|---|
| `<model>` | which model to run (`--list` shows them) | required |
| `--num-examples` | first N problems: GSM8K test problems, Sudoku validation puzzles, or Maze validation mazes | 16 |
| `--steps` | sampling steps (= NFE) | the lab script's: 512 GSM8K, 180 Sudoku, 800 Maze |
| `--temperature` | sampling temperature T | 1 |
| `--batch-size` | problems per batch | 4 GSM8K (fits a 6 GB GPU), 64 Sudoku, 16 Maze |
| `--seed` | random seed: the random starting state and the sampling noise, not the problems | 1 |
| `--state-update` | how the state moves between steps: `law` (the lab's sampler) or `flow` (a flow-matching step that moves only part of the way; NOTATION.md §3) | `law` |
| `--init` | the starting state: `tokens` (the lab's random tokens) or `gauss` (random mixtures of tokens, $\mathrm{softmax}(\varepsilon/T)\,E$ with Gaussian $\varepsilon$; NOTATION.md §3) | `tokens` |

The output goes to a new folder `raw_data/<model>/steps<S>_T<T>_n<N>_bs<B>_seed<seed>_<date>/` (with `_gaussinit` and `_flow` before the date for `--init gauss` and `--state-update flow`). Time grows with problems × steps. On Pablo's RTX 2060, 16 GSM8K problems × 32 steps take about 1.5 min, 128 Sudoku puzzles × 256 steps about 3.5 min, and 16 mazes × 256 steps about 1.2 min.

Each recording also keeps **step 0**: the random starting state the first step reads (the random tokens, or the random mixtures of `--init gauss`), decoded and scored like a step. The dashboard shows it as the first step, so you can see what the model starts from. Only the generated part starts random: the prompt (the question, the puzzle, the maze) is fed clean at every step. The Sudoku clue cells and the maze walls you see in the generated grid are the model's own copy of the prompt, so they start random too.

A GSM8K problem is correct when the program the model writes returns the right answer. A Sudoku puzzle is correct when the whole grid equals its unique solution. A maze is correct when the grid marks a shortest path from S to G and copies every other cell of the maze; any shortest path counts, as in the paper, so the recording also keeps exact match with the one labelled path.

## The dashboard

```bash
.venv/bin/python scripts/build_dashboard.py   # raw_data/ -> dashboard/data/
xdg-open dashboard/index.html                  # no server needed
```

Rebuild after every new recording. Recordings that have not changed are skipped.

**Pick the run** in the experiment menu at the top of the page. It groups the runs by task. Within a task they are ordered by model, then by steps $N$, temperature $T$, number of problems and seed, and each sampler variant (`gauss init`, `flow update`) sits right under the run it pairs with. The experiments table and the list of the "Compare experiments" group use the same order. A GSM8K run shows the program as text at each step; a Sudoku or Maze run shows the grid. Steps start at 0, the random start.

The **Slots** menu picks which slots the plots use: the generated content (the program, the blank cells, the open cells), the generated copies of the prompt (clues; walls, start and goal), GSM8K's tail (EOS and padding), all generated slots, or the **whole sequence**, which also shows the prompt in the problem views. Wherever a view mixes several kinds of slots, a thin colored strip on top of each token or cell says which kind it is.

The **Settle detection** group asks when a problem has settled, so that sampling can stop: from its settling step on, the correctness of its decode no longer changes. It is off by default; tick it in the **Plots** panel. Pick a signal (entropy, log-gap, JS, TV, token changes, ...) and a threshold: each problem stops at the first step where its signal crosses the threshold, and keeps the answer decoded there. A stop counts as settled when it comes at or after the problem's settling step, and as early before it, even if the answer there happens to be scored right. The group sweeps every threshold and plots the share of problems stopped settled and the number of steps spent against it, marks the threshold that stops every problem settled at the fewest steps, compares the signals, and can make the threshold relax as sampling goes on. Thresholds are chosen per experiment, on the same problems they are scored on. For the same rules with cross-validation, run `.venv/bin/python scripts/stopping_rules.py` (no GPU, about 3 min).

`dashboard/data/` is not committed, so a fresh clone must build it first; until then the page says "No data yet". The first build of a GSM8K recording also downloads its tokenizer (`HuggingFaceTB/SmolLM-135M`, a few MB) into `.cache/huggingface/`, so it needs network once. If it can't, the build still works but shows token ids instead of text; the next build with network fixes those experiments by itself. Sudoku and Maze need no download.

A recording made before 2026-11-17 has no step 0. To add it, `.venv/bin/python scripts/add_step0.py --all` reruns each such recording, checks that the rerun gives the same results, and adds the step-0 files (it takes as long as the recordings did, on the GPU).

## Sharing recordings

Recordings (`raw_data/`) are not in git: they are too large. Send them as an archive instead:

```bash
python3 scripts/recordings.py list                   # your recordings
python3 scripts/recordings.py export --all           # all of them -> exports/*.tar.gz
python3 scripts/recordings.py export <tag>           # just one
python3 scripts/recordings.py import <file.tar.gz>   # add the ones you don't have yet
```

Import never deletes or overwrites anything: it adds only the recordings you don't already have (compared by a hash of their contents, so it does not matter what the folders are called). If you have A, B, D and import an archive of A, B, C, you end up with A, B, C, D. Rebuild the dashboard afterwards. Adding step 0 to a recording changes its hash: if you imported it before 2026-11-17, delete your copy before importing it again, or you get a second one.

## The lab's own evaluation

To score only the final answers, as the paper does, run the lab's own script for a model through our wrapper, `scripts/run_lab_sample.sh`. It runs the lab script unmodified, with our venv, the flash-attn stand-in, checkpoints loaded on the CPU and every output in our folders:

```bash
NUM_EXAMPLES=32 STEPS=64 TEMPERATURE=0.3 scripts/run_lab_sample.sh gsm8k-ft50k
NUM_EXAMPLES=128 STEPS=256 TEMPERATURE=1 scripts/run_lab_sample.sh sudoku-hard
NUM_EXAMPLES=16 STEPS=256 TEMPERATURE=1 scripts/run_lab_sample.sh maze-hard
.venv/bin/python scripts/summarize_runs.py     # table of all results
```

Results go to `runs/<model>/`. Without `NUM_EXAMPLES` it runs the whole evaluation set: for GSM8K that takes about 75 s × STEPS on a 6 GB RTX 2060. The wrapper also takes the path of any lab sampling script in place of a model name (AGENT_DOCUMENTATION.md §6).

Run the lab's scripts directly only on a machine with flash-attn and a large GPU. By default they read and write inside `github/law/`, so point them at our folders, with absolute paths, because the scripts change directory:

```bash
CKPT_PATH=$PWD/checkpoints/owt/baselines/ar-400000.ckpt \
OUTPUT_DIR=$PWD/runs/owt/baselines/ar \
CACHE_DIR=$PWD/data_cache \
  github/law/scripts/sample/owt/baselines/ar.sh
```

## Getting the lab's updates

This shows the new commits and changed files in each lab repo. Then commit the new versions so the whole team moves to them:

```bash
scripts/lab.sh update
git add <the folders it lists> && git commit -m "Bump lab repos" && git push
```

When a teammate has bumped the versions, a normal `git pull` moves your lab folders too (`init` turns this on).

## Rules

- Never commit checkpoints or other large files. GitHub rejects anything over 100 MB. `.gitignore` already blocks the usual checkpoint formats, `checkpoints/`, `data_cache/`, `raw_data/`, `dashboard/data/` and `exports/`.
- Don't edit anything inside `hf/` or `github/law/`.
- Bump the lab versions in a commit of their own. That way it's clear when results changed because the lab's code or checkpoints changed.
- Check that the GPU is free (`nvidia-smi`) before a run: only one fits at a time on a small GPU.
