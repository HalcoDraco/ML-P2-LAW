#!/usr/bin/env python3
"""One entry point for the archived study, native collection and the report."""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from BAIGES.interpretability import HERE


def module(name, arguments):
    sys.argv = [name, *map(str, arguments)]
    runpy.run_module("BAIGES.interpretability." + name, run_name="__main__")


def build():
    compiler = shutil.which("latexmk")
    if compiler is None:
        raise RuntimeError("Install a TeX distribution with latexmk, or use 'assets' for tables and figures only")
    paper = HERE / "paper"
    command = [compiler, "-pdf", "-interaction=nonstopmode", "-halt-on-error",
               "-outdir=build", "-jobname=interpretability", "main.tex"]
    with (paper / "build.log").open("w") as log:
        result = subprocess.run(command, cwd=paper, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"LaTeX failed; see {paper / 'build.log'}")
    shutil.copy2(paper / "build/interpretability.pdf", paper / "interpretability.pdf")


def assets():
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "law-interpretability-mpl-cache"))
    from BAIGES.interpretability import analysis, figures
    (HERE / "results").mkdir(exist_ok=True)
    with (HERE / "results/analysis.log").open("w") as log, redirect_stdout(log):
        analysis.main()
    figures.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, help="tokenizer.json with adjacent tokenizer_config.json")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ["reproduce", "assets", "build", "validate"]:
        commands.add_parser(name)
    collector = commands.add_parser("collect", help="Run a native collector; remaining arguments pass through")
    collector.add_argument("study", choices=["geometry", "clock", "revision", "full-width", "dimensions"])
    collector.add_argument("arguments", nargs=argparse.REMAINDER)
    data = commands.add_parser("prepare", help="Generate frozen revision candidates (GPU-free)")
    data.add_argument("--task", choices=["math", "sudoku", "maze"], required=True)
    data.add_argument("--output", type=Path, required=True)
    data.add_argument("--maze-source", type=Path)
    data.add_argument("--sudoku-limit", type=int, default=1600)
    raw = commands.add_parser("analyze-raw", help="Reduce retained geometry shards; see README for layout")
    raw.add_argument("study", choices=["geometry"])
    raw.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.tokenizer:
        os.environ["LAW_TOKENIZER_PATH"] = str(args.tokenizer.resolve())
    if args.command in ["reproduce", "assets"]:
        from BAIGES.interpretability.validate import source_integrity
        source_integrity()
        assets()
    if args.command in ["reproduce", "build"]:
        build()
    if args.command in ["reproduce", "validate"]:
        from BAIGES.interpretability.validate import main as validate
        validate()
    if args.command == "collect":
        names = {"full-width": "geometry.full_width", "dimensions": "geometry.population_collect"}
        name = names.get(args.study, args.study + ".collect")
        module(name, args.arguments)
    if args.command == "prepare":
        arguments = ["--task", args.task, "--output", args.output,
                     "--sudoku-limit", args.sudoku_limit]
        if args.maze_source:
            arguments.extend(["--maze-source", args.maze_source])
        module("revision.data", arguments)
    if args.command == "analyze-raw":
        for name in ["final", "compact_data"]:
            (args.root / "reports" / name).mkdir(parents=True, exist_ok=True)
        for name in ["extract_core", "deep_geometry", "embedding_summary", "relevant_layer_geometry",
                     "structural_analysis", "strict_structure", "archive"]:
            module("geometry." + name, [args.root])
    if args.command in ["reproduce", "assets", "build"]:
        print(json.dumps(dict(tables=str(HERE / "results/tables"),
                              figure=str(HERE / "results/figures/latent_geometry.pdf"),
                              report=str(HERE / "paper/interpretability.pdf")), indent=2))


if __name__ == "__main__":
    main()
