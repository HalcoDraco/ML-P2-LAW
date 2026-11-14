# experiments_pablo

Pablo's local experiments on *when to stop reasoning* in LAW. This page covers the basics only. The full procedures are in [AGENT_DOCUMENTATION.md](AGENT_DOCUMENTATION.md), and the notation and metric definitions are in [NOTATION.md](NOTATION.md).

Run every command from the repo root (`ML-P2-LAW/`).

## 1. Setup (once)

```bash
experiments_pablo/scripts/setup_env.sh      # creates experiments_pablo/.venv (Python 3.12)
experiments_pablo/scripts/download.sh \
  tinygsm/finetune/law/finetune_tinygsm_law_ee_replace_p10_p90_elbo_last_only_temperature_rng_3_bs_512/2-50000.ckpt
```

The checkpoint (about 2.7 GB) lands in `experiments_pablo/checkpoints/`.

## 2. Record a run

This samples GSM8K problems with LAW and saves what the model predicts after **every** step:

```bash
nvidia-smi                                   # check that the GPU is free first
experiments_pablo/.venv/bin/python experiments_pablo/scripts/record_trajectories.py \
  --num-examples 32 --steps 64 --temperature 0.3
```

| Option | Meaning | Default |
|---|---|---|
| `--num-examples` | first N problems of the GSM8K test set | 16 |
| `--steps` | sampling steps (= NFE) | 32 |
| `--temperature` | sampling temperature T | 0.1 |
| `--batch-size` | problems per batch (4 fits on the 6 GB GPU) | 4 |
| `--seed` | random seed | 1 |
| `--ckpt` | checkpoint to load | the bs_512 `2-50000.ckpt` above |

The output goes to a new folder under `experiments_pablo/raw_data/tinygsm/.../steps<S>_T<T>_n<N>_bs<B>_seed<seed>_<date>/`. Time grows with problems × steps: 16 problems × 32 steps take about 75 s.

## 3. Build and open the dashboard

```bash
experiments_pablo/.venv/bin/python experiments_pablo/scripts/build_dashboard.py   # raw_data/ -> dashboard/data/
xdg-open experiments_pablo/dashboard/index.html                                     # no server needed
```

Rebuild after every new recording. Recordings that have not changed are skipped. Pick the run in the experiment selector at the top of the page.

## 4. Full lab evaluation (final answers only)

To score only the final answers, as the paper does, use the lab's own script through our wrapper:

```bash
NUM_EXAMPLES=32 STEPS=64 TEMPERATURE=0.3 experiments_pablo/scripts/run_lab_sample.sh \
  github/law/scripts/sample/tinygsm/finetune/law/finetune-tinygsm-law-ee-replace-p10-p90-elbo-last-only-temperature-rng-3-bs-512.sh
experiments_pablo/.venv/bin/python experiments_pablo/scripts/summarize_runs.py     # table of all results
```

Without `NUM_EXAMPLES` it runs the whole test set, which takes about 75 s × STEPS.
