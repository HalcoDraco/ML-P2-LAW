# Interpreting LAW: latent structure and state reuse after problem edits

Roger Baiges Trilla's code and evidence for the report appendices “Latent state dynamics”, “State reuse after prompt edits” and the clock comparison in “Training and schedule ablations”. [Metrics and protocols](METRICS.md)

## Experiments

| Experiment | What it measures | Sample | Report |
|---|---|---|---|
| State reuse after problem edits (`revision/`) | Start from problems LAW solved with a stable decoded output, edit the prompt, then run extra passes from the old answer's expected embeddings $c$ or from fresh noise. Both restart the clock at $t=1$ with the same pass budget. A separate control holds the clock at the source's final input value | 500 initially solved problems per task and edit kind (GSM8K/GSM-Plus, Sudoku, Maze) | Figures A5–A6 and Tables A19–A21 |
| Structure of the refinement state (`geometry/`) | Cosine similarity of cell updates by relative row and column offset, matched middle-block contrasts, and $d_{90}$ at four readouts of the final pass | 1,000 problems per task (TinyGSM, Sudoku, Maze), with 872 outside the pilot. The dimension analysis uses eight answer positions per problem | Figure A4 and Tables A17–A18 |
| Clock alignment (`clock.py`) | At $T=0.1$, compare relative distance between middle-block activations of 32- and 128-pass runs at equal clock values and at equal pass indices. Count exact agreement between final token sequences | 123 TinyGSM confirmation inputs | “Training and schedule ablations”, Time and temperature at inference |

The edit and geometry runs use frozen checkpoints, $T=1$ and argmax decoding. The edit experiment uses 5,000 bootstrap draws of 250 source-pair blocks for paired 95% intervals and applies Holm correction over 156 comparisons. The four middle-block contrasts use 5,000 problem-level resamples and 10,000 sign flips with Holm correction.

## Outputs

| Output (in `results/interpretability/`) | Report | Written by |
|---|---|---|
| `figures/latent_geometry.pdf` | Figure A4 | `figures.py` |
| `tables/primary_contrasts.csv`, `latex/middle_block_contrasts.tex` | Table A17, inlined in the report | `geometry/full_width_analysis.py`, `support_assets.py` |
| `latex/dimension_readouts_table.tex` | Table A18 | `support_assets.py` |
| `figures/revision_main.pdf`, `figures/revision_effect.pdf` | Figures A5–A6 | `revision_assets.py` |
| `latex/revision_full_table.tex` | Table A19 | `revision_assets.py` |
| `latex/math_budget_table.tex` | Table A20 | `revision_assets.py` |
| `latex/clock_table.tex` | Table A21 (`revision_clock_control.tex` in the report) | `figures.py` |
| `tables/clock_alignment.csv` | TinyGSM clock comparison in “Training and schedule ablations” | `clock.py` |
| `tables/*.csv`, `latex/numbers.tex` | Statistics behind them (`analysis.py`: accuracy grid, paired contrasts, Holm) | `analysis.py`, `figures.py` |
| `validation.json` | Checks of evidence hashes and numerical claims | `validate.py` |
| `native_equivalence.json` | Record: the native loader (`native.py`) reproduces the lab sampler's fields exactly on CPU | collection check |

Compact evidence lives in `data/interpretability/` with SHA-256s in `manifest.json`. Protocols and cohort identities live in `configs/interpretability/`. For the clock comparison, `clock_report/focused_alignment.csv` preserves the archive row for the published comparison. It gives mean distances of 0.292 by pass index and 0.157 by clock and exact sequence agreement of 44.7%. The archived source ships the aggregated row. The GPU collector can regenerate the per-problem measurements for a supplied checkpoint.

## Commands

From the repository root, with the package installed (`pip install -e .`):

| What | Command | Hardware and time |
|---|---|---|
| Rebuild all tables and figures from the shipped evidence | `python -m law_refinement.interpretability.run assets` | CPU, about 10 s; no model is loaded |
| Check evidence hashes and the numbers | `python -m law_refinement.interpretability.run validate` | CPU, seconds |
| Both | `python -m law_refinement.interpretability.run reproduce` | CPU |
| Collect the coordination maps (full hidden width) | `python -m law_refinement.interpretability.run collect full-width --help` | GPU (collected with PyTorch 2.7.1, CUDA 12.8) |
| Collect the layer dimensions | `python -m law_refinement.interpretability.run collect dimensions --help` | GPU |
| Build the edited-problem candidates | `python -m law_refinement.interpretability.run prepare --task math\|sudoku\|maze --output <dir>` | CPU (math needs GSM-Plus: `LAW_GSMPLUS_PATH` or `data_cache/gsmplus-test.jsonl`) |
| Run the revision experiment | `python -m law_refinement.interpretability.run collect revision --help` | GPU |
| Collect the report's TinyGSM clock comparison | `python -m law_refinement.interpretability.run collect clock --checkpoint <ckpt> --output outputs/interpretability/clock` | GPU |
| Reduce the collections into the shipped evidence | `python -m law_refinement.interpretability.geometry.full_width_analysis --help`, `...geometry.population_analysis --help` (5,000 resampling draws), `...geometry.dimension_bands --help` | GPU or CPU |

Collectors load the lab's code from `external/law` and the `flash_attn` stand-in from `src/shims/`, check the protocol identities in `configs/interpretability/` before resuming, and need `omegaconf`, `einops`, `tokenizers`, `huggingface_hub`, `datasets` beside PyTorch. Give them output and scratch folders under `outputs/`. Printed statistics of `assets` go to `outputs/interpretability/analysis.log`.

## Additional experiments

The exploratory extensions cover [alignment across budgets, temperatures and seeds](../../../other_experiments/interpretability_clock_alignment/README.md), [additional figures and an offline explorer](../../../other_experiments/interpretability_views/README.md), [layer, centering and dimension controls](../../../other_experiments/interpretability_controls/README.md), and [the earlier 128-problem trajectory study](../../../other_experiments/interpretability_trajectory_geometry/README.md).

## Tests

Run `python -m unittest discover -s tests/interpretability -t .` for the CPU numerical tests. PyTorch is required by tests that import collection code.
