# LAW interpretability: final package

This folder contains the maintained experiment code, compact evidence and
[English report](paper/interpretability.pdf). It reproduces independently of
the older pilots archived under `BAIGES/_archive/`.

## Reproduce

From the repository root, using Python 3.11 or newer:

```bash
python -m venv BAIGES/interpretability/.venv
BAIGES/interpretability/.venv/bin/pip install -r BAIGES/interpretability/requirements.txt
BAIGES/interpretability/.venv/bin/python BAIGES/run.py
```

Use an existing environment if these dependencies are already installed.
PDF compilation also requires `latexmk` and the LaTeX packages listed in
`paper/main.tex`. Reproduction is offline and does not load a model.

| Command after `python BAIGES/run.py` | Action |
|---|---|
| No arguments, or `reproduce` | Recompute statistics, figures and PDF; validate everything |
| `assets` | Regenerate tables and figures |
| `build` | Compile the PDF from existing assets |
| `validate` | Check evidence hashes, numerical claims and report layout |

## What is included

| Experiment | Sample | Main question |
|---|---|---|
| Coordination | 1,000 problems per task, full hidden coordinates | Which cells change together across passes? |
| Dimension | Same 1,000 problems, eight answer positions each | How does representation diversity vary across layers of the final pass? |
| Revision | Separate 500 initially correct, stable problems per task | Does keeping the old response state help after the prompt changes? |

Geometry uses TinyGSM, Sudoku and Maze; math revisions use GSM8K/GSM-Plus.
Their samples and accuracies are distinct. Layer profiles describe variance,
not information loss. Spatial similarity is descriptive rather than causal.
Revision results measure adaptation on selected sources rather than general
benchmark accuracy. [METRICS.md](METRICS.md) defines the measurements and controls.

## Layout

| Path | Purpose |
|---|---|
| `run.py` | Implementation of the shared command line |
| `analysis.py`, `validate.py` | Statistics, integrity checks and numerical verification |
| `figures.py`, `support_assets.py`, `revision_assets.py` | Figures, tables and report numbers |
| `geometry/`, `revision/`, `clock/` | Native collection and experiment analyses |
| `native.py`, `runtime.py`, `grading.py`, `variants.py`, `maze.py` | Model loading and task support |
| `data/`, `protocols/` | Compact evidence, frozen identities and protocols |
| `results/` | Generated tables, vector figures and offline revision explorer |
| `paper/` | Integrable LaTeX section and final PDF |
| `tests/` | Numerical and collection checks |

Large activation archives and weights are stored separately. The evidence bundle
keeps hashes, source snapshots and run receipts. Earlier measurements remain
available as controls; the report uses the 1,000-problem replacements for
coordination and population dimension.

## Collect new data

Collection is separate from report reproduction. It requires a frozen checkpoint,
the identified input cohort and the dependencies in `requirements-collection.txt`,
installed in an environment that already provides compatible PyTorch/CUDA.
Use these command groups to inspect the required arguments:

```bash
python BAIGES/run.py collect full-width --help
python BAIGES/run.py collect dimensions --help
python BAIGES/run.py collect revision --help
python BAIGES/run.py prepare --help
```

Provide absolute output and Scratch paths for cluster runs. The collectors check
protocol identities before resuming. Report reproduction never submits jobs.
Historical personal RunAI launchers are archived separately; the final collectors
do not depend on them.

## Edit the report

Edit `paper/section.tex` for the main text, `paper/appendix.tex` for the appendix
and `paper/main.tex` for the layout and authors. Recompile from the repository
root with `python BAIGES/run.py build`.

Figure sources are `figures.py`, `revision_assets.py` and `support_assets.py`.
The `assets` command regenerates figures, numerical macros and table contents
from the bundled data. The PDF and editable sources are included together.

## Tests

The full numerical test suite also imports the collection runtime. Run it from
the repository root in an environment with PyTorch and the collection
dependencies, after initializing the laboratory submodules with
`scripts/lab.sh init`:

```bash
python -m unittest discover -s BAIGES/interpretability/tests
```
