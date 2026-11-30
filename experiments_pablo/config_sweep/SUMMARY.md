# Config sweep: summary

*A plain-language summary of the report (`config_sweep.ipynb`), written 2026-11-30.*

**Status:** finished. Everything planned was run and analysed, on Sudoku and Maze only (GSM8K was dropped on 2026-11-29), on your RTX 2060.

**In short:**
- **Sudoku:** early in the run the sampler leaves the training distribution, because it is far ahead of its clock: its state is cleaner than anything training shows at that time.
- **Maze:** the sampler stays close to the training distribution.
- **The time $t$:** it tells the model how much to trust randomly corrupted tokens, but almost nothing about the model's own states.
- **Other clocks:** none solves more problems than the lab's, but constant clocks make Maze settle sooner.

## 1. What was tested, and why

**Background:**
- **Training:** the looped pass at time $t$ only ever sees one kind of input, the model's one-pass prediction from the correct answer with about a share $t$ of its cells replaced by random tokens.
- **Sampling:** from pass 3 on, the looped pass gets the output of a looped pass instead, which training never shows.
- **The clock:** after the first pass, $t$ is the model's only sign of how far sampling has gone.

### Hypothesis 1: the sampler stays in the training distribution (your question)

At the same $t$, the network gives the same kind of output from the sampler's state as from training's corrupted answer.
- **Why:** if this holds, the sampler feeds the next pass inputs like those of training. If not, the model works on inputs it was never trained on.
- **What we expected instead:**
  - early in the run, the sampler gets ahead of its clock, because one looped pass improves the state much faster than the clock advances;
  - on the problems the model gets wrong, it falls behind near the end.
- **How:** 64 runs: 2 tasks × 4 temperatures ($T$ = 0.1, 0.5, 1, 2) × 4 values of $N$ × 2 seeds.
  - Each run had 8 problems, each sampled twice.
  - At about 40 passes of each run, two training-style passes ran at the sampler's own $t$.
  - Their outputs were compared with the sampler's by distances between distributions and between vectors. A distance is meaningful only against the natural spread, so we also measured two training draws against each other, and two sampler runs against each other.
  - We also computed an effective time: the training time whose output is as clean as the sampler's.

### Hypothesis 2: $t$ tells the model how much to trust its input, differently for tokens and for soft states (yours)

In training, tokens at $t$ have about a share $1 - t$ of correct cells. Soft states are much cleaner than $t$ suggests.
- **Why:** after pass 1, $t$ is the only progress signal. If the model reads it badly, the clock is a lever we could tune.
- **How:** 8 runs, with $N = 128$ and 16 problems, 8 of them ones the model had failed.
  - Fixed inputs were given at 13 times $t'$. We counted how many correct cells each output kept, and how many wrong cells it repaired.
  - The inputs: corrupted tokens at several noise levels; training's soft states; the sampler's own states after $k$ passes; and those states rounded to tokens.

### Hypothesis 3: a clock matched to the sampler's state works better than the lab's

- **Why:** if the sampler is ahead of its clock, a matched clock might settle sooner or let late passes fix errors. That would change when to stop.
- **How:** 24 runs, on the same 16 problems, with three other clocks:
  - one matched to the effective time;
  - $t = 1$ throughout;
  - $t = 0.001$ after pass 1.

  We compared them with the lab's clock on problems solved and on how fast the answers settle.

### Also tested, and not tested
- **Side check:** do two runs of the same problem, from different random starts, make their errors in the same cells?
- **Not tested:** GSM8K, which was dropped.
- **Dropped from the first version of the plan:** comparing the inputs themselves (the sampler's state against the corrupted tokens). They obviously differ, so that comparison is now only context.

## 2. Results

### Hypothesis 1: false on Sudoku early in the run, nearly true on Maze
- **Sudoku: out of distribution from pass 2 to about a quarter of the run.** The sampler is far ahead of its clock.
  - At the peak, its outputs are 2–9 times farther from training's than training's are from each other, more so at higher $T$.
  - After 2 passes, its output is as clean as training's prediction from an answer with 19–27% of its cells kept, where the clock says about 1%.
  - After 5 passes, it is as clean as training's with 53–67% kept.
  - Below $t \approx 0.75$, both sides sit at the solution and agree again.
- **Maze: nearly in distribution.**
  - One pass from pure noise already gets about 98% of the cells right, because the walls, start and goal are copied from the prompt.
  - After that, the sampler's outputs stay close to training's at the same $t$: at the peak, 1.8 times training's own spread at most.
  - It is not ahead of its clock, and it falls behind at the end because some mazes end wrong.
- **On both tasks, the network's internal vector differs from training's.** This is the vector just before the output layer. It differs even where the predictions agree.
- **On both tasks, the runs that end wrong fall behind near the end.** There, training's nearly clean input gives the right answer. The evidence is thin: only 22 of the 1,024 sampled trajectories (64 runs × 8 problems × 2) ended wrong.

### Hypothesis 2: true for tokens, false for soft states
- **Corrupted tokens: $t$ sets the trust (Sudoku).**
  - At $t' = 1$ the model keeps only 88–94% of their correct cells.
  - At $t' \le 0.8$ it keeps all of them and repairs every wrong one, for inputs with up to 60% of the cells randomized.
  - On Maze even tokens barely respond (at most 1 point), since the answer is mostly copied from the prompt.
- **The model's own states: almost no effect.**
  - Over the whole range of $t'$, keep and repair move by a few points at most.
  - The model's late errors stay: even at the best $t'$, it repairs at most 13% of them on Sudoku and 5% on Maze.
  - A lower $t'$ only makes the same answer more confident.
- **The difference is not soft states against tokens.** The sampler's states rounded to tokens behave like the soft states, not like corrupted tokens. What differs is the kind of error: random noise is repaired at any $t' < 1$, and the model's own errors at none.
- **A fully correct answer given at $t' = 1$ is kept:** 100% on Sudoku, 99.8% on Maze.

### Hypothesis 3: false
- **No clock solves more problems than the lab's.** The alternatives solve the same number or up to 2 fewer of 16, at every $T$, on both tasks.
- **But on Maze, the two constant clocks settle much sooner.** Every maze reaches its final correctness by pass 6–17, against 31–66 with the lab's clock or the matched one, with at most one maze fewer solved. On Sudoku, every clock settles within 3–13 passes.
- **With $t = 1$ throughout, the sampled final decode is noisier.** On Maze at $T = 2$, it gets 5/16 correct, against 10/16 with the argmax.
- **For stopping:**
  - **The clock cannot fix errors.** After the first pass, no $t$ makes the model fix its own errors, and late passes almost never fix a wrong answer (one late fix in 32 runs). This supports stopping once the answer has settled.
  - **A constant clock might save passes on Maze.** This is untested beyond these 16 mazes.

### Side check: yes
After the first pass, two runs of a problem make their errors in mostly the same cells. Their agreement is about 0.8, where 0 means independent errors and 1 means the same cells. So the errors belong to the problem, not to the random start.

**Limits:**
- The sets are small: in the distribution test, 8 problems per run, nearly all solved; 16 problems in the other tests.
- Sudoku and Maze only.
- One machine.
