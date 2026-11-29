# Handoff: learned detection on SCITAS (2026-11-29)

Temporary file. Pablo will delete it once the next session has read it. Nothing below has been run or set up yet.

## What Pablo asked

Run the learned detection experiment (`experiments_pablo/learned_detection/PLAN.md`) on the SCITAS cluster. That means setting up the repo there first, and adjusting the sampling settings to fit the new hardware. He asked whether to connect Claude to Jed or to Izar first.

## What was decided

**Izar first** (V100 32 GB, account `master`). Reasons given to Pablo:

- Only Phase 2 needs the cluster, and it needs a GPU: about 5.5 h of recordings on the RTX 2060 (PLAN.md §2.2, §13). Jed has no GPUs.
- Phase 1 runs on the 24 existing recordings in `experiments_pablo/learned_detection/old/settle_detection/data/` (11 GB, local only), on the CPU. Its fits take about 1–3 h in the background, so they can run on Pablo's machine. Use Jed (account `cs-433` only) only if those fits turn out too slow.
- The sampling settings (batch size, memory, speed of the `flash_attn` stand-in with emulated bf16, whether to use both GPUs of a node) can only be measured on the V100.
- If SCITAS's home filesystem is shared between Jed and Izar, the clone on Izar also serves Jed. **This has not been checked.**

## Read before acting

1. `experiments_pablo/AGENTS.md`, last section "Pablo's compute clusters": accounts, QOS, limits and his rules.
2. `experiments_pablo/learned_detection/PLAN.md`, mainly §2.2 (Phase 2 grid, pairing, cost per problem and pass), §10 (choices to confirm), §12 (procedure) and §13 (estimate).
3. `AGENT_DOCUMENTATION.md` for the environment (§4.2), the recorder (§5.2) and the faithfulness check.
4. `tail -n 30 experiments_pablo/RESEARCH_NOTEBOOK.md`.

## Hard rules (Pablo's, from experiments_pablo/AGENTS.md)

- **No Slurm job without Pablo's direct confirmation, the pilot and debug jobs included** (`sbatch`, `srun`, `salloc`, `Sinteract`, arrays). Before each job, tell him what it runs, plus the cluster, account, partition, QOS, GPUs and wall time. Read-only queries (`sinfo`, `squeue -u $USER`, `sacct`, `sacctmgr show assoc where user=$USER`) are fine.
- **Work only inside the repo's folder on the cluster.** Don't touch dotfiles, conda envs, module defaults or shared folders. Point `UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR`, `XDG_CACHE_HOME`, `TRITON_CACHE_DIR` and `MPLCONFIGDIR` into the repo's `.cache/` before running `scripts/setup_env.sh`. If uv must be installed, install it inside the repo, without letting the installer edit the shell profile.
- On Izar, use the `debug` QOS (1 h, at most 2 GPUs, one job at a time) whenever the job fits.
- Record every cluster job in the notebook: cluster, account, partition, QOS, job ID, GPUs, and the wall time used (`sacct -j <id> --format=JobID,Elapsed,AllocTRES`). Record the repo's path on the cluster in `experiments_pablo/AGENTS.md` once it exists.

## Setup plan proposed to Pablo (not started)

Everything below happens on the Izar login node, with no jobs:

1. **Repo:** push it from Pablo's machine over SSH into a clone on Izar, so the cluster needs no GitHub credentials for the private repo, and fetch the results back the same way. Pablo has not confirmed this route yet; ask how the connection works if it's unclear.
2. **Lab submodules:** `scripts/lab.sh init`. They're public, so the login node can fetch them itself if it has internet.
3. **Venv:** run `scripts/setup_env.sh` after redirecting the caches as above. Check `module avail` for Python and uv first.
4. **Checkpoints:** copy `sudoku-hard`, `maze-hard` and `gsm8k-ft50k` from the local `checkpoints/` (already sha256-checked) instead of downloading them again. Copy the Phase 1 recordings only if Phase 1 is to run there.
5. **Checks:** check whether `/home` is shared with Jed, and check the quota (`df`/quota tools).

Then propose GPU jobs to Pablo, one at a time: a faithfulness check and timing on the V100, then PLAN.md's pilot (Sudoku, chunk A0, $N = 32$, $T = 0.1$), then the Phase 2 grid. GSM8K costs 163 ms per problem and pass locally, mostly CPU-side scoring, so the node's CPU cores matter for it.

## Open design issue to raise with numbers

Phase 2 pairs each new run with a half recorded on the RTX 2060, by problem, batch and seed (PLAN.md §2.2). A V100 run won't be bit-identical to it, even at the same batch size, and a larger batch would also change the random draws. The rule "one machine per comparison" therefore suggests re-recording Phase 2's base settings on Izar for the chunks it uses:

| Task | Chunks | Base setting | RTX 2060 time |
|---|---|---|---|
| Sudoku | A0 + B0 | $N = 512$, $T = 1$ | about 22 min |
| Maze | A0 + B0 | $N = 512$, $T = 1$ | about 29 min |
| GSM8K | A0, A1, B0, B1 | $N = 256$, $T = 0.1$ | about 3 h |

Estimate the extra time on the V100 once it has been timed, and let Pablo decide.
