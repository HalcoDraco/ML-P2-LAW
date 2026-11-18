# experiments_pablo

Pablo's local experiments on *when to stop reasoning* in LAW. This page covers the basics only. The full procedures are in [AGENT_DOCUMENTATION.md](AGENT_DOCUMENTATION.md), and the notation and metric definitions are in [NOTATION.md](NOTATION.md).

Run every command from the repo root (`ML-P2-LAW/`).

## 1. Models

Everything here runs a **model**: one of the lab's sampling scripts plus a checkpoint the lab released. The models are listed in [`models.toml`](models.toml), and every script takes a model name. To see them, with their task and whether their checkpoint is downloaded:

```bash
experiments_pablo/.venv/bin/python experiments_pablo/scripts/registry.py
```

| Model | Task | What |
|---|---|---|
| `gsm8k-ft50k` | GSM8K | LAW fine-tuned from Duo for 50k steps: the paper's main GSM8K result |
| `gsm8k-ft15k`, `gsm8k-scratch` | GSM8K | The same run at 15k steps; LAW trained from scratch |
| `sudoku-hard`, `sudoku-hard-seed2`, `sudoku-hard-seed3` | hard Sudoku | Three training seeds of the paper's main Sudoku run |
| `maze-hard`, `maze-hard-seed2`, `maze-hard-seed3` | Maze (20×20) | Three training seeds of the paper's main Maze run |
| `maze-hard-noreg` | Maze (20×20) | The same run without temperature regularization |

When the lab releases new checkpoints, they become new entries in `models.toml` (AGENT_DOCUMENTATION.md §4.7).

## 2. Setup (once)

On a fresh clone (any machine), run `scripts/lab.sh init` first (the lab's code and checkpoint pointers), then:

```bash
experiments_pablo/scripts/setup_env.sh                   # creates experiments_pablo/.venv (Python 3.12; needs uv)
experiments_pablo/scripts/download.sh gsm8k-ft50k        # the checkpoint of a model (2.7 GB)
experiments_pablo/scripts/download.sh sudoku-hard        # (457 MB)
experiments_pablo/scripts/download.sh maze-hard          # (128 MB)
```

**Only viewing the dashboard?** Run `setup_env.sh`, import a teammate's recordings (section 5), then build it (section 4). That needs neither a checkpoint nor the GPU.

Checkpoints land in `experiments_pablo/checkpoints/`, and each download is checked against its sha256. `download.sh` uses the venv's `hf` CLI, so no `pip install huggingface_hub` is needed (on Debian/Ubuntu it fails anyway, with `externally-managed-environment`). The Sudoku puzzles and the mazes are generated, not downloaded: the first run of each task generates them once (about 13 min for Sudoku, 22 min for Maze).

## 3. Record a run

This runs a model and saves what it predicts after **every** step:

```bash
nvidia-smi                                   # check that the GPU is free first
experiments_pablo/.venv/bin/python experiments_pablo/scripts/record_trajectories.py \
  gsm8k-ft50k --num-examples 32 --steps 64 --temperature 0.3
experiments_pablo/.venv/bin/python experiments_pablo/scripts/record_trajectories.py \
  sudoku-hard --num-examples 128 --steps 256 --temperature 1
experiments_pablo/.venv/bin/python experiments_pablo/scripts/record_trajectories.py \
  maze-hard --num-examples 16 --steps 256 --temperature 1
```

| Option | Meaning | Default |
|---|---|---|
| `<model>` | which model to run (`--list` shows them) | required |
| `--num-examples` | first N problems: GSM8K test problems, Sudoku validation puzzles, or Maze validation mazes | 16 |
| `--steps` | sampling steps (= NFE) | the lab script's: 512 GSM8K, 180 Sudoku, 800 Maze |
| `--temperature` | sampling temperature T | 1 |
| `--batch-size` | problems per batch | 4 GSM8K (fits the 6 GB GPU), 64 Sudoku, 16 Maze |
| `--seed` | random seed: the random starting state and the sampling noise, not the problems | 1 |
| `--state-update` | how the state moves between steps: `law` (the lab's sampler) or `flow` (a flow-matching step that moves only part of the way; NOTATION.md §3) | `law` |
| `--init` | the starting state: `tokens` (the lab's random tokens) or `gauss` (random mixtures of tokens, $\mathrm{softmax}(\varepsilon/T)\,E$ with Gaussian $\varepsilon$; NOTATION.md §3) | `tokens` |

The output goes to a new folder `experiments_pablo/raw_data/<model>/steps<S>_T<T>_n<N>_bs<B>_seed<seed>_<date>/` (with `_gaussinit` and `_flow` before the date for `--init gauss` and `--state-update flow`). Time grows with problems × steps: 16 GSM8K problems × 32 steps take about 1.5 min, 128 Sudoku puzzles × 256 steps about 3.5 min, and 16 mazes × 256 steps about 1.2 min.

Each recording also keeps **step 0**: the random starting state the first step reads (the random tokens, or the random mixtures of `--init gauss`), decoded and scored like a step. The dashboard shows it as the first step, so you can see what the model starts from. Only the generated part starts random: the prompt (the question, the puzzle, the maze) is fed clean at every step. The Sudoku clue cells and the maze walls you see in the generated grid are the model's own copy of the prompt, so they start random too.

A GSM8K problem is correct when the program the model writes returns the right answer. A Sudoku puzzle is correct when the whole grid equals its unique solution. A maze is correct when the grid marks a shortest path from S to G and copies every other cell of the maze; any shortest path counts, as in the paper, so the recording also keeps exact match with the one labelled path.

## 4. Build and open the dashboard

```bash
experiments_pablo/.venv/bin/python experiments_pablo/scripts/build_dashboard.py   # raw_data/ -> dashboard/data/
xdg-open experiments_pablo/dashboard/index.html                                     # no server needed
```

Rebuild after every new recording. Recordings that have not changed are skipped. Pick the run in the experiment selector at the top of the page. A GSM8K run shows the program as text at each step; a Sudoku or Maze run shows the grid. Steps start at 0, the random start. The **Slots** menu picks which slots the plots use: the generated content (the program, the blank cells, the open cells), the generated copies of the prompt (clues; walls, start and goal), GSM8K's tail (EOS and padding), all generated slots, or the **whole sequence**, which also shows the prompt in the problem views. Wherever a view mixes several kinds of slots, a thin colored strip on top of each token or cell says which kind it is.

The **Stopping rules** group asks when sampling could have stopped. Pick a signal (entropy, log-gap, JS, TV, token changes, ...) and a threshold: each problem stops at the first step where its signal crosses the threshold, and keeps the answer decoded there. The group sweeps every threshold and plots the accuracy and the number of steps spent against it, compares the signals, and can make the threshold relax as sampling goes on. Thresholds are chosen per experiment, on the same problems they are scored on. For the same rules with cross-validation, run `experiments_pablo/.venv/bin/python experiments_pablo/scripts/stopping_rules.py` (no GPU, about 25 s).

`dashboard/data/` is not committed, so a fresh clone must build it first; until then the page says "No data yet". The first build of a GSM8K recording also downloads its tokenizer (`HuggingFaceTB/SmolLM-135M`, a few MB) into `experiments_pablo/.cache/huggingface/`, so it needs network once. If it can't, the build still works but shows token ids instead of text; the next build with network fixes those experiments by itself. Sudoku and Maze need no download.

A recording made before 2026-11-17 has no step 0. To add it, `experiments_pablo/.venv/bin/python experiments_pablo/scripts/add_step0.py --all` reruns each such recording, checks that the rerun gives the same results, and adds the step-0 files (it takes as long as the recordings did, on the GPU).

## 5. Share recordings with teammates

Recordings (`raw_data/`) are not in git: they are too large. Send them as an archive instead:

```bash
python3 experiments_pablo/scripts/recordings.py list                # your recordings
python3 experiments_pablo/scripts/recordings.py export --all        # all of them -> experiments_pablo/exports/*.tar.gz
python3 experiments_pablo/scripts/recordings.py export <tag>        # just one
python3 experiments_pablo/scripts/recordings.py import <file.tar.gz>   # add the ones you don't have yet
```

Import never deletes or overwrites anything: it adds only the recordings you don't already have (compared by a hash of their contents, so it does not matter what the folders are called). If you have A, B, D and import an archive of A, B, C, you end up with A, B, C, D. Rebuild the dashboard afterwards (section 4). Adding step 0 to a recording changes its hash: if you imported it before 2026-11-17, delete your copy before importing it again, or you get a second one.

## 6. Lab evaluation (final answers only)

To score only the final answers, as the paper does, run the lab's own script for a model through our wrapper:

```bash
NUM_EXAMPLES=32 STEPS=64 TEMPERATURE=0.3 experiments_pablo/scripts/run_lab_sample.sh gsm8k-ft50k
NUM_EXAMPLES=128 STEPS=256 TEMPERATURE=1 experiments_pablo/scripts/run_lab_sample.sh sudoku-hard
NUM_EXAMPLES=16 STEPS=256 TEMPERATURE=1 experiments_pablo/scripts/run_lab_sample.sh maze-hard
experiments_pablo/.venv/bin/python experiments_pablo/scripts/summarize_runs.py     # table of all results
```

Results go to `experiments_pablo/runs/<model>/`. Without `NUM_EXAMPLES` it runs the whole evaluation set: for GSM8K that takes about 75 s × STEPS.
