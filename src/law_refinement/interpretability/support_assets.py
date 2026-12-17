"""Report tables for matched middle-block effects and final-pass effective dimension."""
from law_refinement.interpretability import LATEX
from law_refinement.interpretability.analysis import choose
from law_refinement.interpretability.formatting import tex_interval
from law_refinement.interpretability.geometry.full_width_analysis import PRIMARY_CONTRASTS
from law_refinement.interpretability.population import load_population


def table(path, header, rows, columns, width=r"\textwidth"):
    newline = chr(92)*2 + "\n"
    text = ("\\begin{tabular*}{"+width+"}{@{\\extracolsep{\\fill}}"+columns+"@{}}\n\\toprule\n" + " & ".join(header) + newline
            + "\\midrule\n" + newline.join(" & ".join(row) for row in rows) + newline
            + "\\bottomrule\n\\end{tabular*}\n")
    path.write_text(text)


def matching_table(primary):
    rows = []
    for task, point, relation, label, contrast in PRIMARY_CONTRASTS:
        row = choose(primary, task=task, point=point, relation=relation)
        effect = f"{row['mean']:+.4f}".replace("0.", ".")
        low = f"{row.ci_low:.4f}".replace("0.", ".")
        high = f"{row.ci_high:.4f}".replace("0.", ".")
        p = "<.001" if row.holm_p < .001 else f"{row.holm_p:.3f}".removeprefix("0")
        rows.append([label, contrast, str(int(row.n)), rf"${effect}$\,\ci{{{low}}}{{{high}}}", f"${p}$" if p.startswith("<") else p])
    table(LATEX / "middle_block_contrasts.tex",
          ["Task", "Contrast", "Problems", r"Difference [95\% CI]", "Adjusted $p$"], rows, "llrrr", width=r"\linewidth")


def build(primary):
    matching_table(primary)
    _, bands = load_population()
    readouts = []
    for task, middle, last, label, width in [("math", "block_06", "block_12", "TinyGSM", 768),
                                             ("sudoku", "block_04", "block_08", "Sudoku", 512),
                                             ("maze", "block_04", "block_08", "Maze", 256)]:
        points = [choose(bands, task=task, point=p) for p in ["input", middle, last, "outgoing_carry"]]
        values = [tex_interval(p.d90, p.low, p.high, digits=0, signed=False) for p in points]
        readouts.append([r"\textbf{" + label + "}", str(width), *values])
    table(LATEX / "dimension_readouts_table.tex", ["Task", "Width", "Input", "Middle", "Last", "Next-pass state"],
          readouts, "lccccc")
