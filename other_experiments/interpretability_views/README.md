# Other views of the interpretability results

Part of the interpretability study ([its README](../../src/law_refinement/interpretability/README.md)), by Roger. The report does not use these views; it uses Figure A1 and Figure A2 instead.

**Question.** How do the two report experiments look from other angles: the math edits at every extra-pass budget, the layer profile of $d_{90}$ on its own, and every accuracy cell and comparison in one browsable page?

**Outcome.** No new result: the same numbers as Figure A1, Tables A10 and A11 and Figure A2(c), drawn differently.

| File | What |
|---|---|
| `views.py` | Draws the three views from the package's evidence and tables, then checks the explorer's embedded data (208 accuracy cells, 52 comparisons) |
| `explorer.html` | Template of the explorer (Plotly is inlined when it is built) |
| `results/figures/math_revision_budgets.{pdf,png}` | Math accuracy after each edit, state kept or reset, at 8 to 64 extra passes |
| `results/figures/effective_dimension.{pdf,png}` | Figure A2(c) alone |
| `results/figures/revision_explorer.html` | Offline interactive explorer of all revision results |

**Rerun.** From the repository root, after `python -m law_refinement.interpretability.run assets`: `python other_experiments/interpretability_views/views.py` (CPU, seconds; needs `plotly` and `seaborn`).
