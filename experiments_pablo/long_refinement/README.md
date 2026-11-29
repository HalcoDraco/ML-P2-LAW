# Long refinement: does further refinement change the correctness?

Pablo's question (2026-11-23): is further refinement unlikely to change the correctness? On the first 16 problems of each task, with $N = 2048$ passes and three time schedules (`scripts/record_trajectories.py --time`; NOTATION.md §3, "Variants of the time conditioning"):

| Test | `--time` | Passes |
|---|---|---|
| 1 | `lab` | the lab's time grid over 2048 passes, $t$ from 1 down to about $1/2048$ |
| 2 | `lab<M>-const0` | a full run of $M$ = context-length passes (prompt included: 180 Sudoku, 800 Maze, 512 GSM8K), then $t = 0$ until pass 2048 |
| 3 | `const1` | $t = 1$ at every pass |

Settings, as in the settle-detection study (`../learned_detection/old/settle_detection/`; `heldout_stopping/` until 2026-11-24): `gsm8k-ft50k` at $T = 0.1$, batch 4; `sudoku-hard` and `maze-hard` at $T = 1$, batch 64 and 16; seed 1. The three recordings of a task start from the same random tokens $z$ and share step 0 and pass 1 (at $t = 1$ in every schedule). They are in `raw_data/<model>/steps2048_*`, so the dashboard shows them.

Test 2 was first recorded with $t = 1$ after the full run (`lab<M>-const1`, 2026-11-23), a mistake in the request. Pablo corrected it to $t = 0$ on 2026-11-24; the two $t = 1$ recordings were deleted and replaced. At $t = 0$ the log-linear schedule gives $\alpha_0 = 1$, $\sigma = 0$ (NOTATION.md §3).

```bash
.venv/bin/python experiments_pablo/long_refinement/run_recordings.py          # the queue and its status
.venv/bin/python experiments_pablo/long_refinement/run_recordings.py --run    # record what is missing (about 5 h)
.venv/bin/python experiments_pablo/long_refinement/analyze.py                 # the tables
```

Stop the queue after the running recording with `touch experiments_pablo/long_refinement/STOP`. Its log is `queue.log` (git-ignored). GSM8K was skipped at Pablo's request (2026-11-23 17:14, after a quarter of its first test); `--only gsm8k` records it.

## Results (Sudoku and Maze; tests 1 and 3 of 2026-11-23, test 2 of 2026-11-24)

Problems correct at pass $M$ → pass 2048, argmax decode (sampled decode $\eta_{\mathrm{raw}}$ in brackets); $M$ = 180 for Sudoku and 800 for Maze:

| Test | Sudoku | Maze |
|---|---|---|
| 1, `lab` | 16 → 16 (16 → 16) | 14 → 15 (14 → 15) |
| 2, `lab<M>-const0` | 16 → 16 (16 → 16) | 15 → 15 (15 → 15) |
| 3, `const1` | 16 → 16 (16 → 16) | 14 → 14 (15 → 14) |

- After a full run (test 2, then $t = 0$), no argmax decode changes correctness and no top-1 token changes. The prediction is frozen (mean TV between passes $1 \times 10^{-13}$ on Sudoku, $5 \times 10^{-6}$ on Maze) and gets sharper: on Maze the mean entropy over the cells halves from pass 800 to 2048 ($1.4 \times 10^{-4}$ to $7.3 \times 10^{-5}$ nats). The sampled decode flips in one maze only, with one uncertain cell (maze 8: wrong on 11 of 1,248 passes).
- The deleted first version of test 2 ($t = 1$ after the full run) gave the same argmax result, but $t = 1$ made $\hat p$ less sharp: mean entropy ×5 on Maze ($7.3 \times 10^{-4}$ nats at pass 2048, 31 cells above 0.01 against 5 at pass 800) and ×44 on Sudoku. Its sampled decode flickered in 5 mazes (1,844 flips after pass 800, 11–15 correct per pass).
- With $t = 1$ throughout (test 3), every problem settles by pass 8; Maze ends one maze short of the lab grid.
- On the lab grid to 2048 (test 1), one maze settles correct only at pass 870 (pass 800 is at $t = 0.61$ there).
- On Maze the sampled decode keeps flipping under $t = 1$ (test 3: 5 mazes, 1,841 flips after pass 800) while the argmax stays correct: decode noise at $T = 1$, not refinement.

Details: `../RESEARCH_NOTEBOOK.md` (2026-11-23 16:12, 16:40, 17:16; 2026-11-24 11:43, 11:57) and `../RESEARCH_PLAN.md` (O13, H14).
