"""Interpreting LAW: latent structure and state reuse after problem edits."""
from pathlib import Path

from law_refinement.paths import CONFIGS, DATA, LAB, RESULTS, ROOT  # noqa: F401  (ROOT, LAB used by collectors)

HERE = Path(__file__).resolve().parent     # the code (templates such as revision/explorer.html)
DATA_DIR = DATA / "interpretability"       # compact evidence shipped with the code
PROTOCOLS = CONFIGS / "interpretability"   # frozen protocols and cohort identities
RESULTS_DIR = RESULTS / "interpretability" # generated tables, figures and checks
LATEX = RESULTS_DIR / "latex"              # generated LaTeX tables and numbers of the report


def shipped(relative):
    """Map a path of the original bundle ('data/...', 'protocols/...', 'results/...') to the delivery."""
    first, _, rest = str(relative).partition("/")
    return {"data": DATA_DIR, "protocols": PROTOCOLS, "results": RESULTS_DIR}[first] / rest
