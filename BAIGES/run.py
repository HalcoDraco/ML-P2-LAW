#!/usr/bin/env python3
"""Run the final study; no arguments reproduces and validates the report."""
from pathlib import Path
import runpy
import sys


if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.append("reproduce")
    runpy.run_path(str(Path(__file__).resolve().parent / "interpretability/run.py"),
                   run_name="__main__")
