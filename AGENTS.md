# ML-P2-LAW

Our team's working repo for the LAW research project with the lab (paper: *Loopholing All the Way*). Our own code, notebooks, notes and results live here and are pushed to our private GitHub repo (`HalcoDraco/ML-P2-LAW`). [README.md](README.md) has the team-facing version of this file.

## Research objective

**Main objective: find out when to stop reasoning in the LAW model.**

LAW refines a continuous state for a fixed number of steps. Every step feeds the next one the expected embedding $c = \hat p\,E$ under the model's prediction $\hat p$, and tokens are decoded only once, after the last step. We want to know when this refinement can stop without losing accuracy: per problem, using signals visible during sampling, so that fewer steps (NFE) are spent or a correct answer is not overwritten later.

The papers in `related_work/` study this question for discrete diffusion language models, and we borrow ideas from them:

| Paper | Idea to borrow |
|---|---|
| Prophet, *Diffusion Language Models Know the Answer Before Decoding* (arXiv 2508.19982) | Answers often converge long before the last step. Stop and decode everything once the top-1 vs top-2 logit gap over the answer region clears a threshold. |
| SchED, *Progress-Aware Confidence Schedules* (Findings of ACL 2026) | The same early exit, with a confidence threshold that relaxes smoothly as decoding progresses. |
| *Time Is a Feature* (arXiv 2508.09138) | Intermediate answers oscillate, and a correct one can be overwritten. Vote over the answers seen across steps, or use their temporal stability (temporal semantic entropy). |
| Loopholing (arXiv 2510.19304) and LAW (arXiv 2610.30068) | The models themselves: a continuous state carried between steps. The LAW paper never reads answers from intermediate steps, so none of these signals has been tested on LAW yet. |

`related_work/Diffusion_Loopholing_LAW.html` compares the samplers visually. `experiments_pablo/NOTATION.md` maps our notation to the paper's and the code's, and defines the per-step signals (correctness, top-1 token, margin, entropy, JS and TV between steps) that Pablo records with `experiments_pablo/scripts/record_trajectories.py` and plots in a static dashboard, `experiments_pablo/dashboard/index.html` (build its data with `experiments_pablo/scripts/build_dashboard.py`).

## Layout

| Path | What | Editable |
|---|---|---|
| `hf/law/` | Submodule of https://huggingface.co/nadjushenka12/law: the lab's OWT and TinyGSM checkpoints and per-run READMEs | No (read-only) |
| `hf/LAW-cs433/` | Submodule of https://huggingface.co/aerdna/LAW-cs433: the lab's hard-Sudoku checkpoints (3 training seeds) and, under `maze/`, its Maze-Hard checkpoints (3 training seeds and a run without regularization), with their configs | No (read-only) |
| `github/law/` | Submodule of https://github.com/ilievanadezhda/law: the lab's training, sampling and evaluation code | No (read-only) |
| `checkpoints/` | Real checkpoints downloaded on demand, mirroring the `hf/law/` layout; other lab repos under `checkpoints/<name>/` (gitignored) | Local only |
| `scripts/lab.sh` | Helper: `init`, `update`, `add`, `download` | Yes |
| `related_work/` | PDFs of related-work papers, kept for reference (named by arXiv ID / ACL Anthology ID) and some auxiliary diagrams | Yes |
| everything else | Our own work | Yes |

## Rules

- **The lab folders are read-only.** Never edit, commit or push inside `hf/*/` or `github/law/`. Their push URLs are disabled, and nobody else can see commits made there. To change lab code, copy it into our own folders and edit the copy.
- Our repo only records which commit of each lab repo is used. Bump a version only with `scripts/lab.sh update`, then commit the bump on its own.
- **The lab publishes checkpoints in more than one Hugging Face repo.** Each is a submodule `hf/<name>`; `scripts/lab.sh` reads the list from `.gitmodules`. Add a new one with `scripts/lab.sh add <owner>/<name>` and commit `.gitmodules` and `hf/<name>` on their own.
- **The `.ckpt` files in `hf/*/` are Git LFS pointers** (tiny text stubs), not weights. In `hf/law/` the real files are about 2.5 GB each, about 249 GB in total. Download only the ones needed with `scripts/lab.sh download <path>`, or `scripts/lab.sh download --repo <name> <path>` for `hf/<name>`; they land at `checkpoints/<same path>` (`checkpoints/<name>/<same path>` for repos other than `hf/law`). Load weights from `checkpoints/`.
- **The lab's scripts write inside `github/law/` by default.** Always override their paths with absolute paths into our repo: `CKPT_PATH=$PWD/checkpoints/...`, `OUTPUT_DIR=$PWD/...` and `CACHE_DIR=$PWD/data_cache`.
- Never commit checkpoints or other large binaries. GitHub rejects files over 100 MB, and `.gitignore` blocks `*.ckpt`, `*.pt`, `*.pth`, `*.safetensors`, `checkpoints/` and `data_cache/`.
- Clone with plain `git clone`, then run `scripts/lab.sh init`. If git-lfs is installed later, re-run `init`, which stops git-lfs from auto-downloading all the checkpoints into `hf/`.

## Commands

```bash
scripts/lab.sh init                                      # first time, after cloning
scripts/lab.sh update                                    # pull the lab's updates and show what changed
scripts/lab.sh add <owner>/<name>                        # a new lab Hugging Face repo -> submodule hf/<name>
scripts/lab.sh download owt/baselines/ar-400000.ckpt     # needs the `hf` CLI: pipx install huggingface_hub (plain pip fails on Debian/Ubuntu, PEP 668)
scripts/lab.sh download --repo LAW-cs433 seed1/81-15385.ckpt   # a file of hf/LAW-cs433 -> checkpoints/LAW-cs433/

# Run a lab script against our folders:
CKPT_PATH=$PWD/checkpoints/owt/baselines/ar-400000.ckpt \
OUTPUT_DIR=$PWD/eval_runs/owt/baselines/ar \
CACHE_DIR=$PWD/data_cache \
  github/law/scripts/sample/owt/baselines/ar.sh
```
