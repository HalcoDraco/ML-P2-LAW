"""Train one arm, then evaluate baseline and held-out-selected EMA checkpoints."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--variant", choices=["mixed", "injected"], required=True)
    args = parser.parse_args()
    os.environ["HF_HOME"] = str(args.scratch / "hf_cache")
    os.environ["PYTHONPYCACHEPREFIX"] = str(args.scratch / "pycache")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    package = __spec__.parent  # law_refinement.training.math_training
    output = args.home / args.variant
    output.mkdir(exist_ok=True)
    plan = json.loads((args.home / "plan.json").read_text())
    with (output / "pipeline.log").open("a", buffering=1) as log:
        def run(command):
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, bufsize=1)
            for line in process.stdout:
                log.write(line)
                print(line, end="", flush=True)
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)

        run([sys.executable, "-u", "-m", package + ".train", "--home", str(args.home),
             "--scratch", str(args.scratch), "--variant", args.variant])
        checkpoints = [("baseline", Path(plan["checkpoint"])), ("best", output / "best.ckpt")]
        import torch
        # Avoid running identical final/best weights twice when selection is the last update.
        best_step = torch.load(output / "best.ckpt", mmap=True, map_location="cpu", weights_only=True)["step"]
        if best_step != plan["steps"]:
            checkpoints.append(("final", output / "final.ckpt"))
        for name, checkpoint in checkpoints:
            run([sys.executable, "-u", "-m", package + ".evaluate",
                 "--home", str(args.home), "--checkpoint", str(checkpoint),
                 "--output", str(output / ("evaluation_" + name))])
    (output / "complete.json").write_text(json.dumps(dict(finished_unix=time.time(),
                                          checkpoints=[name for name, _ in checkpoints])) + "\n")
    print("Training and GSM8K evaluation completed: " + args.variant, flush=True)


if __name__ == "__main__":
    main()
