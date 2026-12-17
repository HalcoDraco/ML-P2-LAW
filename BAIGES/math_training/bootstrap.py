"""CPU-only preparation inside this experiment's private RCP directory."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    os.environ["PIP_CACHE_DIR"] = str(args.scratch / "pip_cache")
    os.environ["XDG_CACHE_HOME"] = str(args.scratch / "xdg_cache")
    env = args.home / ".venv"
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(env)], check=True)
    python = str(env / "bin/python")
    subprocess.run([python, "-m", "pip", "install", "datasets==3.6.0", "tokenizers==0.21.1",
                    "omegaconf==2.3.0", "einops==0.8.1", "huggingface-hub==0.30.2"], check=True)
    subprocess.run([python, "-c", "import torch;print('PRESERVED TORCH',torch.__version__)"] , check=True)
    subprocess.run([python, "-m", "pip", "freeze"], stdout=(args.home / "environment.txt").open("w"), check=True)
    os.environ["HF_HOME"] = str(args.scratch / "hf_cache")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    subprocess.run([python, "-u", str(Path(__file__).with_name("prepare.py")),
                    "--home", str(args.home), "--scratch", str(args.scratch)], check=True)


if __name__ == "__main__":
    main()
