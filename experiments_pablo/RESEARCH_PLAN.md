# Research plan: Pablo, LAW project

The current state of my research: goal, status, objectives, hypotheses, next steps and the numbers to compare against. **Last updated: 2026-11-14.**

## Index

1. [How to use this file](#1-how-to-use-this-file)
2. [Goal and scope](#2-goal-and-scope)
3. [Current status](#3-current-status)
4. [Objectives](#4-objectives)
5. [Hypotheses](#5-hypotheses)
6. [Open questions](#6-open-questions)
7. [Next steps](#7-next-steps)
8. [Reference numbers (paper vs. ours)](#8-reference-numbers)
9. [Constraints and resources](#9-constraints-and-resources)

## 1. How to use this file

- This is a **living document**: edit sections in place so they always describe *now*, and bump "Last updated". The history of how we got here goes in [RESEARCH_NOTEBOOK.md](RESEARCH_NOTEBOOK.md) (append-only). Procedures go in [AGENT_DOCUMENTATION.md](AGENT_DOCUMENTATION.md).
- **Objectives** (§4) and **hypotheses** (§5) have stable IDs (O1, H1, …). Never reuse an ID. Set the status to *done* or *dropped* (objectives), or *supported*, *refuted* or *inconclusive* (hypotheses), and give the evidence: run folder plus notebook date.
- Items marked *(proposed)* are the agent's suggestions, not agreed with Pablo or the lab yet. Pablo confirms or deletes them.
- Keep it short. If a section grows past a screen, move details to the notebook and link them.

## 2. Goal and scope

- **Project:** research with the lab on LAW, *Loopholing All the Way: Language Modeling with pure Self-Conditioning* ([arXiv 2610.30068](https://arxiv.org/abs/2610.30068); code in `github/law/`, checkpoints in `hf/law/`). LAW is a continuous generative model built purely on self-conditioning. Each sampling step feeds the next one the *expected embedding* under the denoiser's prediction, and tokens are decoded once, at the end.
- **This folder:** my own experiments, run locally on an RTX 2060 (6 GB). The first goal is to master the evaluation pipeline on the smallest task with released checkpoints: **TinyGSM → GSM8K accuracy**. OWT has checkpoints but is scored by perplexity and is much more expensive; Maze and Sudoku have no checkpoints.
- The research question beyond reproduction is still to be defined with the lab (§6).

## 3. Current status

*As of 2026-11-14 16:20.*

- ✅ Local environment (Python 3.12, torch 2.7.0, lab pins) and pipeline work on the RTX 2060. Two local patches were needed, both outside the lab code: a flash-attn stand-in and CPU checkpoint loading (AGENT_DOCUMENTATION.md §7).
- ✅ Downloaded and verified (sha256) the main fine-tuned checkpoint: `tinygsm/finetune/law/finetune_tinygsm_law_ee_replace_p10_p90_elbo_last_only_temperature_rng_3_bs_512/2-50000.ckpt`.
- ✅ Smoke test: 16 problems, 8 steps → 2/16. The model writes well-formed `simple_math_problem()` programs.
- ⏹ The full GSM8K run (1319 problems, 64 steps, T=1) was **stopped on request** after 62/165 batches. It produced no accuracy, because the lab code only writes and scores samples after the last batch. Folder: `runs/tinygsm/finetune/law/finetune-tinygsm-law-ee-replace-p10-p90-elbo-last-only-temperature-rng-3-bs-512/steps64_T1.0_nall_20261114-154223/` (logs only). Paper reference for that setting: **39.9%**.
- So far the only measured accuracy is the 16-problem smoke test (§8).

## 4. Objectives

| ID | Objective | Status |
|---|---|---|
| O1 | Run LAW inference locally and get the final GSM8K accuracy of a released checkpoint | partly done: inference works end to end (smoke test, 16 problems); the full run was stopped before it produced an accuracy |
| O2 | Reproduce one paper number locally, within statistical noise: fine-tuned LAW, 64 NFE, T=1 → 39.9% (Table 10) | open: needs a finished run (full set, or a subset with a wider CI) |
| O3 | *(proposed)* Make local evaluation fast enough for NFE sweeps up to 1024: about 24 h per 1024-NFE run today | open |
| O4 | *(proposed)* Reproduce the from-scratch LAW result and the low-NFE trends of Table 10 (T=0.1; the 15k- vs 50k-step fine-tuning checkpoints) | open |

## 5. Hypotheses

| ID | Hypothesis | Status | Evidence |
|---|---|---|---|
| H1 | The local pipeline gives the lab's accuracy. The changes are the flash-attn stand-in, emulated bf16, batch 8 instead of 128, and CPU checkpoint loading; none should change results beyond sampling noise (±2.6 points at n=1319). Expect 39.9% at 64 NFE, T=1. | testing | Shim bit-exact vs reference (`scripts/check_shim.py`); smoke test 2/16 at 8 NFE (paper 8.1%); no full-set result yet |
| H2 | *(proposed)* Running the backbone in fp16 instead of emulated bf16 keeps GSM8K accuracy within noise while sampling about 4–6× faster on Turing (fp16 matmuls 23 TFLOPS vs 3.3) | open | Micro-benchmark only (AGENT_DOCUMENTATION.md §7.4) |
| H3 | *(proposed, from the paper)* Longer fine-tuning hurts at low NFE: the 15k-step checkpoint beats the 50k one at 64 NFE, T=1 (57.4% vs 39.9%) | open | Paper Table 10; not run locally |

## 6. Open questions

- What should my contribution be beyond reproduction? Which ablation or extension does the lab want from us? To be defined with the lab.
- Is the T=1 vs T=0.1 gap at low NFE (39.9% vs 50.7% at 64 NFE) worth studying, e.g. carry temperature vs. prediction temperature? The sampler uses one temperature for both.
- How much of the remaining runtime is the bf16 emulation versus the 49k-vocabulary softmax and carry matmul? Worth profiling before optimizing (O3).

## 7. Next steps

1. Get a finished accuracy at 64 NFE, T=1 and compare with 39.9%. Either the full set (about 1.4 h), or a subset (`NUM_EXAMPLES=200`: about 12 min, ±6.8 points). *(proposed)* First make the launcher save records after every batch, so a stopped run can still be scored (re-scoring: AGENT_DOCUMENTATION.md §4.5).
2. *(proposed)* Same checkpoint at 64 NFE with T=0.1 (paper 50.7%): another 1.5 h, a second check of H1.
3. *(proposed)* O3/H2: add an opt-in fp16 (or fp32) backbone path in our launcher. First compare logits against bf16 on a few batches, then run a 64-NFE GSM8K evaluation and compare accuracy with step 1.
4. *(proposed)* Download the from-scratch main checkpoint (`tinygsm/pretrain/law/02_temperature_x_mode_embedding/tinygsm_law_ee_replace_p10_p90_elbo_last_only_temperature_rng_3/9-192000.ckpt`, 2.7 GB) and the 15k fine-tuning checkpoint (H3).

## 8. Reference numbers

**Paper** (arXiv 2610.30068 v3; Table 10 for 1–64 NFE, main text for 1024). GSM8K test accuracy (%), TinyGSM models, one sample per problem:

| Model (checkpoint) | T | 8 | 16 | 32 | 64 | 1024 |
|---|---|---|---|---|---|---|
| LAW fine-tuned from Duo, bs 512, 50k steps (`finetune/law/..._bs_512/2-50000.ckpt`) | 1 | 8.1 | 21.4 | 33.6 | **39.9** | **48.1** |
| same | 0.1 | 34.2 | 43.1 | 46.6 | 50.7 | 54.0 |
| LAW fine-tuned from Duo, bs 512, 15k steps (`.../0-15000.ckpt`) | 1 | 30.3 | 50.1 | 56.2 | 57.4 | 58.7 |
| same | 0.1 | 29.6 | 39.2 | 44.7 | 47.4 | 53.1 |
| LAW from scratch, temperature range 3 (`pretrain/law/02_.../..._temperature_rng_3/9-192000.ckpt`) | 1 | 4.3 | 12.7 | 21.4 | 27.2 | **42.2** |
| same | 0.1 | 26.4 | 35.4 | 40.8 | 44.0 | 48.8 |
| Duo (ancestral), before LAW fine-tuning | 0.1 | 14.0 | 23.0 | 30.8 | 31.2 | 36.0 |
| Duo | 1 | – | – | – | – | 17.2 |
| LDDM-U | 1 | – | – | – | – | 34.5 |

All values checked against the PDF (`related_work/2610.30068.pdf`). The 1–64 NFE values are from Table 10. The 1024-NFE values are from the text: 48.1 / 54.0 (50k fine-tune), 58.7 / 53.1 (15k fine-tune), and Duo's 17.2 / 36.0 from the abstract and Conclusion; 42.2 (from scratch) and 34.5 (LDDM-U) from the abstract and §4.3; 48.8 (from scratch, T=0.1) from the temperature-regularization ablation (§4.3 Ablations, Figure 7, the ρ=3 run).

**Ours** (regenerate with `experiments_pablo/.venv/bin/python experiments_pablo/scripts/summarize_runs.py`):

| Run (under `runs/tinygsm/finetune/law/finetune-...-bs-512/`) | NFE | T | n | Accuracy | 95% CI | Paper | Duration |
|---|---|---|---|---|---|---|---|
| `smoke_steps8_n16` | 8 | 1 | 16 | 12.5% (2/16) | [0.0, 31.2] | 8.1 | 17 s |
| `steps64_T1.0_nall_20261114-154223` | 64 | 1 | 1319 | *stopped at 496/1319, no result* | | 39.9 | 34 min |

## 9. Constraints and resources

- **GPU:** RTX 2060 6 GB (Turing): no flash-attn, emulated bf16. GSM8K costs about **75 s × NFE** for the full test set, so 64 NFE ≈ 1.4 h and 1024 NFE ≈ 21 h. One run at a time.
- **CPU/RAM/disk:** Ryzen 7 5800X (8 cores / 16 threads), 30 GB RAM, about 760 GB free. Every checkpoint is about 2.7 GB.
- **Released checkpoints:** OWT (LAW, LDDM, baselines) and TinyGSM (LAW from scratch with ablations, fine-tuned from Duo, LDDM). Full list: `find hf/law -name '*.ckpt'`. TinyGSM baselines are in [`jdeschena/s-flm`](https://huggingface.co/jdeschena/s-flm).
