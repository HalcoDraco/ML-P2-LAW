# Controls of the refinement-state structure

Roger Baiges Trilla's exploratory controls extend the [report's matched middle-block contrasts](../../src/law_refinement/interpretability/README.md).

**Question.** Do the structure results hold under controls? (1) Layer and centering controls: is the relation effect (same Sudoku row or box, direct vs. detour Maze cells, same TinyGSM identifier) different between the middle and the last block, with Holm-corrected paired tests? (2) Dimension controls: raw vs. unit-norm $d_{90}$ from the middle block to the next state, and the participation ratio late in the trajectory. (3) On the older 128-problem cohort: are runs with double the pass budget closer when aligned by clock value than by pass index?

**Outcome.** (1) The Sudoku row effect falls from the middle to the last block (0.160 to 0.028), the TinyGSM identifier effect rises (0.015 to 0.085), all Holm $p<0.001$. (2) Unit-norm vectors keep the profile (TinyGSM $30\to127$, Sudoku $23\to8$, Maze $38\to1$); late-trajectory participation ratio is about 1.02 to 1.11. (3) Aligning by pass index gives median distances 11 (TinyGSM), 95 (Sudoku) and 171 (Maze) times larger than aligning by clock.

| File | What |
|---|---|
| `controls.py` | Computes the controls from the package's evidence and its own data, draws the figure, writes the tables, runs the checks moved from `validate.py` |
| `data/dimension_summary.csv`, `data/clock_alignment_by_problem.csv` | Older 128-problem measurements it uses (from [interpretability_trajectory_geometry](../interpretability_trajectory_geometry/README.md)); `manifest.json` holds their sha256 |
| `results/figures/layer_and_centering_controls.{pdf,png}` | Middle vs. last block effects, raw and centered |
| `results/tables/layer_changes.csv`, `centering_layer_tests.csv`, `supporting_geometry.csv` | The tests and the 128-problem summaries |
| `results/latex/structure_controls_table.tex`, `dimension_controls_table.tex` | The two tables of Roger's standalone write-up |

**Rerun.** From the repository root, after `python -m law_refinement.interpretability.run assets`: `python other_experiments/interpretability_controls/controls.py` (CPU, seconds).
