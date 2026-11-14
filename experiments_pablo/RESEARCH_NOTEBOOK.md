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

**2026-11-14 18:20** · Pablo set the project's main objective: find out when to stop reasoning in LAW, borrowing ideas from Prophet, SchED and *Time Is a Feature* (`related_work/`). It is now in the root AGENTS.md ("Research objective"), README.md and RESEARCH_PLAN.md §2, with new objectives O5–O7 and hypotheses H4–H6.

**2026-11-14 18:25** · I checked Pablo's notation and 7-step LAW sampling description against the paper (Algo. 1, eqs. 6–9) and the lab code (`LAWSampler`, `LoopDiT._build_carry`). They are correct except that $f_\theta$ is time-conditioned: $h = f_\theta(c_n, t_n)$. The diagram `related_work/Diffusion_Loopholing_LAW.html` gets the mechanics right. Its fixes are listed in NOTATION.md §4: time conditioning, τ → $T$, mixed step indices, the LAW "training inputs" row, and the EOS/`[PAD]` tail.

**2026-11-14 18:27** · Wrote `scripts/record_trajectories.py` and `scripts/gsm8k_score.py`. The recorder runs the lab's `LAWSampler` unchanged and reads $\hat p$ at every step through a hook on the LM head. Decided against storing every $\hat p$, which would be 22 GB as bf16 logits for 16 problems at 32 steps and 1.8 TB for the whole test set; the metrics are computed during the run in float64 instead (NOTATION.md §6). JS, TV and entropy match SciPy float64 references (JS relative error 2e-5, down to values of 1e-12), and a smoke test on 4 problems at 4 steps passed.

**2026-11-14 18:33** · First trajectory recording (O5 pilot): 16 problems, fine-tuned 50k checkpoint, T=0.1, 32 NFE, batch 4, seed 1. 8/16 are correct at the last step (paper: 46.6%). It took 257 s, about 200 s of which went to the all-pairs JS/TV stage, and wrote 8 MB. Folder: `raw_data/tinygsm/finetune/law/finetune-tinygsm-law-ee-replace-p10-p90-elbo-last-only-temperature-rng-3-bs-512/steps32_T0.1_n16_bs4_seed1_20261114-182823/`.

**2026-11-14 18:36** · Validation: the lab's own evaluation with the same settings (`runs/.../steps32_T0.1_n16_bs4_check-recorder/`) also gives 8/16, with final responses identical to the recorder's for all 16 problems. The recorder therefore observes the sampler without perturbing it. A first attempt at this run died of a broken pipe from a failing `grep` filter (AGENT_DOCUMENTATION.md §8).

**2026-11-14 18:40** · First look at the pilot data. Every problem that ends correct is first correct at step 2–7 of 32 and stays correct; none oscillates. Per-step accuracy ($\eta_{\mathrm{raw}}$) at steps 1–7 is 0, 6, 12, 19, 31, 44 and 50%, then flat. Top-1 changes fall from 5.3% of slots (step 1→2) to 0 by about step 15; half of the slots have their final top-1 token at step 1, and 99% by step 11.

**2026-11-14 18:41** · Numerics at T=0.1. The probability margin is exactly 1.0 for 97% of (slot, step) pairs, and JS between consecutive steps is exactly 0 for 86% of them. The cause is the sampler's bf16 division $g(h)/T$, which makes 93% of the top-1 vs top-2 gaps whole numbers (median 184). The log-gap, not the margin, is the usable confidence signal at this temperature (NOTATION.md §3 item 8, §5).

**2026-11-14 18:45** · Documented the session: NOTATION.md (new: notation mapped between Pablo, paper and code; the sampling and diagram checks; metric definitions; the storage decision), AGENT_DOCUMENTATION.md §4.6 and §5.2 (the recorder and the `raw_data/` format), and updates to RESEARCH_PLAN.md and both AGENTS.md files. Next: plots of the pilot metrics (O6, Pablo).

**2026-11-14 19:07** · At Pablo's request, JS and TV are now recorded only between consecutive steps (that is what he meant). I deleted the pilot's `pairwise.npz` (all pairs of steps) and noted it in its `meta.json`. `record_trajectories.py` now computes `js_prev`/`tv_prev` inside the step loop, which removes the RAM buffer and the all-pairs stage. A rerun of the pilot settings took 75 s instead of 257 s and reproduced every array; `js_prev`/`tv_prev` differ by at most 1.4e-14. Docs updated (NOTATION.md §5–6, AGENT_DOCUMENTATION.md §4.6 and §5.2).

**2026-11-14 20:50** · Built the trajectory dashboard (O6): `dashboard/index.html` (static, opens from disk) and `scripts/build_dashboard.py`, which turns every `raw_data/` recording into its data (`dashboard/data/`, not committed, 4.2 MB for the pilot). It handles experiments that differ in steps, problems, slots, metrics or decoders: a plot whose data is missing is skipped, with the reason. A new (problem, step, slot) array is plotted with no code change. Its numbers match numpy recomputations from the raw arrays (31 checks), and it was tested on synthetic recordings with other shapes and missing data. Also fixed AGENT_DOCUMENTATION.md §5.2: `topk.npz` arrays are (P, S, J, K), not (P, J, S, K). Procedure: AGENT_DOCUMENTATION.md §5.3.

**2026-11-14 20:50** · Seen in the dashboard (pilot, n=16): for each of the 8 problems that end correct, the step after which no top-1 token changes is within one step of the step from which the answer stays correct (answer correct from / top-1 tokens final from: 7/6, 2/3, 4/4, 6/5, 6/6, 3/3, 5/5, 5/5). The 8 that end wrong keep changing until step 6, 9, 9, 14, 15, 15, 21 and 32. The earlier "changes stop by about step 15" (18:40) is the pooled curve, which these problems dominate. Counting only the program slots (before the final EOS) gives the same per-problem steps. Updated H5 in RESEARCH_PLAN.md.

**2026-11-14 22:14** · Second trajectory recording, at Pablo's request: 32 problems, fine-tuned 50k checkpoint (bs_512), T=0.3, 64 NFE, batch 4, seed 1. 18/32 are correct at the last step, for both decoders. It took 264 s (0.22 s/step, 3.5 GiB GPU peak) and wrote 31 MB; dashboard data rebuilt (28 MB). Folder: `raw_data/tinygsm/finetune/law/finetune-tinygsm-law-ee-replace-p10-p90-elbo-last-only-temperature-rng-3-bs-512/steps64_T0.3_n32_bs4_seed1_20261114-220954/`.

**2026-11-14 22:16** · First look (argmax decode): no problem is ever correct and then ends wrong. 16 of the 18 problems that end correct are correct from their first correct step on, at step 3–23 of 64 (median 8). Two oscillate before settling: p23 (correct from step 14, settled from 17) and p27 (from 10, settled from 16). The sampled decode $\eta_{\mathrm{raw}}$ oscillates more (p22, p23 and p26 flip 7–11 times, p26 settling only at step 29), so part of the oscillation comes from the decode's own sampling. Accuracy reaches its final 56% at step 23. Unlike the T=0.1 pilot, convergence is spread over more steps.

**2026-11-14 22:17** · Added `README.md`: a short human guide (setup, recording a run, building the dashboard, the lab's evaluation). AGENTS.md's layout table lists it.
