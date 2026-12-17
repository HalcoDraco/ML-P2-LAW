"""Evaluate a shard of GSM8K with the exact training-time validation protocol."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

from revisions import Question, generate
from teacher import correct

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "math_training"))
from train import Objective, load_model, native


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_split(data, split):
    manifest = json.loads((data / "manifest.json").read_text())
    def read(name):
        path = data / ("gsm8k_" + name + ".jsonl")
        source = manifest
        if name == "test" and not path.exists():
            path = Path(manifest["derived_from"]) / path.name
            source = json.loads((path.parent / "manifest.json").read_text())
            assert source["revisions"]["openai/gsm8k"] == manifest["revisions"]["openai/gsm8k"]
        assert sha(path) == source["sha256"][path.name]
        print("verified", name, source["sha256"][path.name])
        return [json.loads(line) for line in path.read_text().splitlines()]

    def key(row):
        return " ".join(row["question"].lower().split())

    rows = read(split)
    assert len(rows) == {"confirm": 741, "test": 1319}[split]
    seen = {key(r) for name in ("train", "dev") for r in read(name)}
    if split == "test":
        seen.update(key(r) for r in read("confirm"))
    overlap = [i for i, row in enumerate(rows) if key(row) in seen]
    print("split", split, "overlap", overlap, "unique", len(set(map(key, rows))))
    if split == "confirm":
        assert not overlap
    tok = native.Tokenizer.from_file(str(data / "tokenizer.json"))
    encode = lambda text: tok.encode(text, add_special_tokens=False).ids
    sep = encode(manifest["separator"])
    questions = []
    for r in rows:
        text = r["question"].strip()
        prefix = [manifest["bos"], *encode(text), *sep]
        assert len(prefix) < 512
        gold = float(str(r["answer"]).split("####")[-1].replace(",", "").strip())
        questions.append(Question(text, prefix, gold))
    return tok, questions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("split", choices=["confirm", "test"])
    p.add_argument("shard", type=int)
    p.add_argument("shards", type=int)
    p.add_argument("arms", nargs="+", choices=["base", "05", "10", "25"])
    p.add_argument("--nfe", type=int, default=64)
    a = p.parse_args()
    assert 0 <= a.shard < a.shards and a.nfe >= 2
    tok, rows = load_split(a.root / "data", a.split)
    a.output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((a.root / "revision05/protocol.json").read_text())
    grid = torch.linspace(1, 1e-5, a.nfe + 1, device="cuda")
    for arm in a.arms:
        checkpoint = Path(protocol["checkpoint"]) if arm == "base" else a.root / ("revision"+arm) / "best.ckpt"
        digest = sha(checkpoint)
        if arm == "base":
            assert digest == protocol[str(checkpoint.resolve())]
        else:
            assert native.read_checkpoint(checkpoint)["step"] == {"05":450, "10":200, "25":250}[arm]
        model = load_model(checkpoint)
        net = model.backbone.eval().requires_grad_(False)
        trajectory = Objective(net, native.LAB).trajectory_type
        file = a.output / f"{a.split}-{a.shard}-{arm}.jsonl"
        print("start", arm, digest)
        with file.open("x") as out:
            for i in range(16*a.shard, len(rows), 16*a.shards):
                batch = rows[i:i+16]
                drafts = generate(net, batch, tok, trajectory, grid, [a.nfe], 1., 733+i)
                flags = ""
                for j, d in enumerate(drafts, i):
                    ok = correct(d.value, d.question.gold)
                    flags += "1" if ok else "0" if d.value is not None else "X"
                    out.write(json.dumps(dict(index=j, value=d.value, correct=ok, code=d.code))+"\n")
                out.flush()
                print("RESULT", arm, i, flags, flush=True)
        del net, model
    print("FINISHED", a.split, a.shard)


if __name__ == "__main__":
    main()
