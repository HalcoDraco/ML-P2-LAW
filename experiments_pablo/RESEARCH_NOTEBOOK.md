# Research notebook: Pablo, LAW project

Append-only log of relevant events, **oldest first, newest at the bottom**.

How to use it:

- **Read the latest entries:** `tail -n 30 experiments_pablo/RESEARCH_NOTEBOOK.md`. Search the history with `grep -n "<keyword>" experiments_pablo/RESEARCH_NOTEBOOK.md`.
- **Add an entry** at the end of the file for every relevant event: run started or finished (with its result), problem found or fixed, decision taken, procedure added. Format: one paragraph of 1–4 sentences, starting with the local time (CET/CEST) in bold. Name the run folder or file involved so the entry can be traced.

  ```
  **YYYY-MM-DD HH:MM** · What happened, the key number or outcome, and where it lives.
  ```

- **Never edit or delete past entries.** If one turns out to be wrong, add a new entry that corrects it and points to the old one by its timestamp.
- The current state belongs in RESEARCH_PLAN.md, and procedures in AGENT_DOCUMENTATION.md. Keep entries to events.

---

**2026-11-14 15:24** · Created `experiments_pablo/` as my workspace and its venv (Python 3.12, torch 2.7.0 and the lab's pins; `env/requirements.txt`). The smallest task with released checkpoints is TinyGSM → GSM8K accuracy: every checkpoint is the same DiT-small (168M parameters, about 2.7 GB with optimizer state), OWT is scored by perplexity, and Maze/Sudoku have no checkpoints.

**2026-11-14 15:28** · Downloaded the paper's main fine-tuned LAW checkpoint, `tinygsm/finetune/law/finetune_tinygsm_law_ee_replace_p10_p90_elbo_last_only_temperature_rng_3_bs_512/2-50000.ckpt` (2,688,808,916 bytes, about 4 min), with `scripts/download.sh` at the `hf/law` pinned revision `f9162fc`. Its sha256 matches the LFS pointer.

**2026-11-14 15:31** · flash-attn does not support the RTX 2060 (Turing), and the lab's DiT imports it unconditionally. The LAW path only uses its rotary helper, because attention already goes through SDPA. Wrote a pure-PyTorch stand-in in `shims/flash_attn/`. `scripts/check_shim.py` shows it is bit-exact against the reference rotary formula in fp32 and bf16, and matches SDPA for attention.

**2026-11-14 15:33** · Benchmark on the RTX 2060: matmuls run at 3.3 TFLOPS in emulated bf16, 3.7–5.2 in fp32 and 23 in fp16; SDPA takes 5.1, 2.2 and 0.5 ms respectively. Decided to keep the lab's hard-coded bf16 autocast for faithful numerics, and to record fp16/fp32 as a possible speed-up (plan H2).

**2026-11-14 15:37** · The first GSM8K attempts ran out of GPU memory at batch 8 and at batch 4. Diagnosis (scratch script): Lightning restores the 2.7 GB checkpoint onto the GPU; after loading, 3.2 GiB is allocated, of which `gc.collect()` frees 1.9 GiB (Adam state in a reference cycle). Whether that garbage was still there at the first batch depended on GC timing.

**2026-11-14 15:41** · Fix: `shims/law_local_main.py` loads checkpoints onto the CPU (`map_location='cpu'` plus `gc.collect()`), then runs the lab's `main.py` unchanged; `scripts/run_lab_sample.sh` uses it automatically. Smoke test (16 problems, 8 steps, batch 8) passed: 2/16 correct (paper at 8 NFE: 8.1%), 0.52 s per step, peak 4.65 GiB on the card. The generations are well-formed `simple_math_problem()` programs. Run: `runs/tinygsm/finetune/law/finetune-tinygsm-law-ee-replace-p10-p90-elbo-last-only-temperature-rng-3-bs-512/smoke_steps8_n16/`.

**2026-11-14 15:42** · Started the first full evaluation: all 1319 GSM8K test problems, 64 steps, T=1, batch 8, expected about 1.5 h. Paper reference (Table 10, fine-tuned 50k steps, 64 NFE, T=1): 39.9%. Run: `.../finetune-tinygsm-law-ee-replace-p10-p90-elbo-last-only-temperature-rng-3-bs-512/steps64_T1.0_nall_20261114-154223/`.

**2026-11-14 15:50** · Wrote the folder's agent docs: `AGENTS.md`/`CLAUDE.md` (entry point), `RESEARCH_PLAN.md`, this notebook and `AGENT_DOCUMENTATION.md` (procedures, including the fully manual command). Paper reference numbers per NFE are in RESEARCH_PLAN.md §8.

**2026-11-14 16:16** · Stopped the full 64-step run at Pablo's request after 62/165 batches (496 of 1319 problems, 34 min; `exit_status: 143` in `steps64_T1.0_nall_20261114-154223/run_info.txt`). No accuracy could be read: `main._sample_gsm8k` keeps the generations in memory and only writes and scores them after the last batch, so the 496 samples were lost. Measured speed: 29 s per batch of 8 at 64 steps (0.45 s/step), about 75 s × STEPS for the full test set.
