# What each measurement means

`s` indexes **model passes**; `l` indexes **Transformer blocks**; `i` indexes sequence
positions. The hidden width is fixed (Math 768, Sudoku 512, Maze 256); an effective
dimension is a property of a chosen set of vectors, not a change in that width.
`t` is the scalar clock supplied to the model. `tau` is the temperature used when
forming the next expected-embedding carry. They are not interchangeable.

## Full-width spatial displacement graph (main figure)

The replacement study uses 1,000 frozen inputs per task, without filtering on
correctness. It records the middle and last blocks and retains **all coordinates**:
768 in Math, 512 in Sudoku and 256 in Maze. No random coordinate projection is used.
The first 128 replicate the earlier geometry sample; the remaining 872 are new
confirmation inputs. The main maps use the middle block and all 1,000 inputs.

1. Take differences `delta[s,i] = h[s+1,i] - h[s,i]` after the initial eighth of passes.
2. Remove the mean displacement across relevant positions at each pass.
3. Remove each position's mean displacement over time.
4. Compare positions by the cosine of their time-by-coordinate arrays, flattened
   conceptually. Numerically inactive positions are missing, not zero similarity.
5. Average pairs with the same spatial offset within each problem, then average
   those per-problem means. Include both signs; omit self-pairs.

All dot products are exact full-coordinate measurements (up to numerical rounding).
There is no need to store the long flattened vectors. The collector accumulates
`G = sum_s delta_s @ delta_s.T` and a stable Welford temporal-centered Gram matrix.
After selecting the relevant positions, spatial mean removal is double centering
of the selected Gram matrix. Normalizing its diagonal yields the same cosines as
the dense flattened calculation. Independent dense checks on 16 positions in
every batch test this equivalence using all hidden coordinates.

Only the resulting graphs and compact summaries are retained, rather than whole
activation trajectories. The compressed per-problem graphs remain on the cluster;
the local evidence bundle stores problem-level effects, offset summaries and checks.
`raw_motion` and `vector_global_removed` are centering controls; the predefined
primary metric is `vector_fluctuation` at the middle block.

The maps are not attention weights. Spatial labels are added after recording;
they are not model inputs or filters that select high cosines. The blank center
excludes self-pairs and does not denote the physical central cell of the puzzle.
Both maps share a sequential blue scale from -0.075 to 0.30, including all
observed positive and negative values without clipping.
Sudoku uses initially blank output positions; Maze uses open output positions.
Math stores full-content graphs before the final EOS, and separately tests parsed
identifier relations when available, without treating unparseable code as negative
structural evidence.

Strict contrasts match serialized distance and unordered output-token pair;
Maze additionally matches Manhattan distance. Direct paths are contrasted with
detours of at least four extra steps at Manhattan distance 2–6. Columns remain
confounded with exact serialized distance. The new structural intervals bootstrap
problems 5,000 times. Four predefined middle-block confirmation contrasts receive
paired sign-flip tests (10,000 draws) and Holm correction. Other readouts, centering
variants, boxes and columns are reported as controls, not selected for favorable results.

## Dimension, PCA and layer similarity (retained supplementary data)

The final-pass input is the previous pass's expected-embedding carry, not the
initial noisy state. Similar input/output dimensions are therefore compatible
with convergence and do not independently establish information recovery.
In these frozen configurations, embedding renormalization is disabled. For
probabilities supported on K token embeddings, `c = sum_k p_k E_k` has affine
dimension at most K-1. The sampled Maze positions are initially open cells, whose
valid labels are open/path; Sudoku positions are initially blank cells, with nine
valid digits. The observed carry d90 values of 1 and 8 are consistent with
concentration on these alphabets, but we have not directly measured the mass
outside them in this analysis. The affine bound does not require d90 to equal
K-1. Intermediate expansion may reflect contextual variation; TinyGSM's central
concentration may reflect shared features before token readout. These are
interpretations of covariance, not demonstrated semantic mechanisms or losses
of information. Normalizing vector lengths preserves the three profile shapes.

- **Balanced population replacement:** the same 1,000 frozen inputs/task as the
  full-coordinate spatial study. Each contributes eight distinct eligible answer
  positions, drawn uniformly with a deterministic per-input seed, and those
  positions are followed through every layer of the final pass. All 8,000
  position vectors retain their full 768/512/256 coordinates. PCA diagonalizes
  the feature covariance, rather than an 8,000-by-8,000 position Gram matrix.
  Every new decoded output is checked against the corresponding archived native
  trajectory. Raw and unit-normalized profiles are retained. Prefix controls
  use 128, 256, 512 and 1,000 inputs with the same positions per input.
- **Balanced dimension ranges:** 5,000 bootstrap draws resample whole problems,
  including all eight positions together. Each readout's original ordered PCA
  axes stay fixed. Per-problem score means and squares give the exact recentered
  variance along these axes. Eight literal resampled-vector checks per readout
  and independent NumPy eigenspectrum checks validate the calculation. Ranges
  express conditional sensitivity to input sampling. Compact spectra, records,
  checks and summaries are local; selected final-pass vectors remain archived
  on the cluster. `geometry/population_analysis.py` recomputes the summaries.
- **Temporal participation ratio / d90:** fix one problem, position and readout;
  center its vectors across passes and diagonalize the time Gram matrix. For
  nonnegative eigenvalues `lambda`, PR is `(sum lambda)^2 / sum(lambda^2)`;
  d90 is the smallest number of eigenvalues explaining 90% of centered variance.
  Summaries then average positions and aggregate problems. Near-zero variance is
  explicitly marked inactive. A PR near one can reflect a clock-driven direction.
- **Earlier population PR / d90:** use the same 512 sampled relevant vectors (from up to
  128 problems) at each depth at the final pass; center across those vectors.
  This concerns diversity **across inputs and positions**, unlike temporal PR.
  Unit-norm variants help expose norm effects. It does not estimate a convex-hull volume.
- **Population-dimension shading:** pointwise 95% problem-bootstrap **sensitivity
  ranges**, with each readout's original ordered PCA axes held fixed. All positions
  from a problem receive the same weight; each replicate is recentered. Count the
  leading fixed axes explaining 90% of its variance (5,000 resamples; 128 Math or
  127 grid-task problems). These are conditional on the learned axes and sampled
  positions, **not confidence intervals for refitted population PCA rank**. A naive
  refit bootstrap duplicates problems and reduces empirical rank; a 40-draw check
  on Math's input gave median 57 versus the original 72, so it was not used as a CI.
  `geometry/dimension_bands.py` rebuilds the ranges from the retained cluster NPZs;
  the compact CSV/JSON record source hashes and 272 dense numerical checks.
- **PCA trajectories:** fit shared axes to the compared runs of one selected
  problem/position, after centering. PC1/PC2 are directions in that local sample;
  variance percentages refer to those sample vectors. A 99% two-component fit is
  not evidence of an intrinsically two-dimensional model. Full-width vectors are
  used, without a nonlinear embedding or hand-drawn paths. This visual is omitted
  from the one-page report because it is illustrative, not the strongest finding.
- **Linear CKA:** centered Gram-matrix similarity of the same sampled vectors
  at different readouts; the U-centered variant removes the diagonal and applies
  the corresponding centering correction. It compares representation geometry,
  not individual coordinates, causal interactions or accuracy.
- **Carry mixture:** entropy, inverse squared-probability mass, top probability,
  distance to the selected embedding vertex and actual coefficient mass describe
  how the weighted embedding is formed. Softmax coefficients are renormalized for
  probability summaries; the unnormalized mass is retained to audit finite precision.

## Alignment and controlled revision

For the report's clock comparison, run each input at $T=0.1$ for 32 and 128
passes, sharing the initial tokens. Measure the relative Euclidean distance
between the middle-block $h$ at 24 evenly sampled output positions among the
first 128 output slots. The denominator is the mean norm of the two flattened
activation arrays. Take source passes with $t$ between 0.125 and 0.875. At equal
clock values, interpolate the distances on the 128-pass clock grid. At equal
pass indices, use the corresponding integer pass of the longer run. Average
first over the selected passes, then over the 123 confirmation inputs. Exact
token agreement compares the entire final greedy sequence for each pair.

The exploratory clock experiments also compare other budgets and temperatures,
cosine distance, fitted shifts and power warps. They select fit parameters on
discovery inputs and evaluate those parameters unchanged on confirmation inputs.

Revision accuracy is exact problem-level correctness: arithmetic execution against
numeric references; Sudoku against its independently verified unique solution;
Maze against a valid shortest path with the layout preserved. The source must be
correct and token-stable for the last three source passes. The modified prompt is
fixed throughout each continuation. Ground truth is used only to select/evaluate
the retrospective cohort. A deployed error detector or oracle token mask is absent.

`restart` follows a native grid from 1, whereas `hold` repeats the source's last
**model-input** clock. At 64 passes both last input clocks are 0.015634844079613686;
the sampler's next unused clock can differ. `fresh` resets the response prior;
`reuse` transplants the source response carry. Equal continuation passes are not
equal total computation including the original solved source.
