"""Sample a fixed cohort of unique, executable but incorrect FT15k drafts."""
import json
from pathlib import Path
import random
import sys
import torch
from law_refinement.training.post_training.revisions import questions, generate
from law_refinement.training.post_training.teacher import correct
from law_refinement.training.math_training.train import Objective, native, load_model


def main(data, checkpoint, dest):
    tok = native.Tokenizer.from_file(str(data / "tokenizer.json"))
    pool, dev = questions(data / "gsm8k_train.jsonl", tok,
                          json.loads((data / "manifest.json").read_text()), 256, data / "gsm8k_dev.jsonl")
    refs = {r["question"].strip(): r["answer"] for r in
            map(json.loads, (data / "gsm8k_train.jsonl").read_text().splitlines())}
    random.Random(1459).shuffle(pool)
    net = load_model(checkpoint).backbone.eval()
    traj = Objective(net, native.LAB).trajectory_type
    totals = {32: 0, 64: 0}
    with dest.open('x') as stream:
        for i in range(0, len(pool), 16):
            n = 64 if i // 16 % 4 == 3 else 32
            if totals[n] == (50 if n == 64 else 150):
                continue
            grid = torch.linspace(1, 1e-5, n+1, device="cuda")
            for d in generate(net, pool[i:i+16], tok, traj, grid, None, 1.0, 1459+i):
                if d.value is None or correct(d.value, d.question.gold):
                    continue
                q = d.question
                stream.write(json.dumps(dict(question=q.text, reference=refs[q.text], gold=q.gold,
                                             prefix=len(q.prefix), draft=d.code, value=d.value,
                                             n=n, m=d.step, rank=d.rank))+'\n')
                totals[n] += 1
                if totals[n] == (50 if n == 64 else 150):
                    break
            print(i, totals, flush=True)
            if sum(totals.values()) == 200:
                return
    raise RuntimeError("insufficient examples")


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
