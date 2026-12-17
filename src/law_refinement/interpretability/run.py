#!/usr/bin/env python3
"""One entry point for the interpretability part: report assets from shipped evidence, checks and native collection."""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile

from law_refinement.interpretability import LATEX, RESULTS_DIR
from law_refinement.paths import OUTPUTS


def module(name, arguments):
    sys.argv = [name, *map(str, arguments)]
    runpy.run_module("law_refinement.interpretability." + name, run_name="__main__")


def assets():
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "law-interpretability-mpl-cache"))
    from law_refinement.interpretability import analysis, clock, figures
    LATEX.mkdir(parents=True, exist_ok=True)
    log_path = OUTPUTS / "interpretability" / "analysis.log"  # printed statistics; not shipped
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log, redirect_stdout(log):
        analysis.main()
    figures.main()
    clock.report_asset()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, help="tokenizer.json with adjacent tokenizer_config.json")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ["reproduce", "assets", "validate"]:
        commands.add_parser(name)
    collector = commands.add_parser("collect", help="Run a native collector; remaining arguments pass through")
    collector.add_argument("study", choices=["revision", "full-width", "dimensions", "clock"])
    collector.add_argument("arguments", nargs=argparse.REMAINDER)
    data = commands.add_parser("prepare", help="Generate frozen revision candidates (GPU-free)")
    data.add_argument("--task", choices=["math", "sudoku", "maze"], required=True)
    data.add_argument("--output", type=Path, required=True)
    data.add_argument("--maze-source", type=Path)
    data.add_argument("--sudoku-limit", type=int, default=1600)
    args = parser.parse_args()
    if args.tokenizer:
        os.environ["LAW_TOKENIZER_PATH"] = str(args.tokenizer.resolve())
    if args.command in ["reproduce", "assets"]:
        from law_refinement.interpretability.validate import source_integrity
        source_integrity()
        assets()
    if args.command in ["reproduce", "validate"]:
        from law_refinement.interpretability.validate import main as validate
        validate()
    if args.command == "collect":
        names = {"full-width": "geometry.full_width", "dimensions": "geometry.population_collect", "clock": "clock"}
        name = names.get(args.study, args.study + ".collect")
        module(name, args.arguments)
    if args.command == "prepare":
        arguments = ["--task", args.task, "--output", args.output,
                     "--sudoku-limit", args.sudoku_limit]
        if args.maze_source:
            arguments.extend(["--maze-source", args.maze_source])
        module("revision.data", arguments)
    if args.command in ["reproduce", "assets"]:
        print(json.dumps(dict(tables=str(RESULTS_DIR / "tables"), latex=str(LATEX),
                              figures=str(RESULTS_DIR / "figures")), indent=2))


if __name__ == "__main__":
    main()
