"""Fast CPU checks of the staged data, depth law and exact upstream loss gradients."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train import ROOT
from objective import depth_probabilities, upstream_nelbo


def main(home):
    probabilities = depth_probabilities()
    assert torch.all(probabilities > 0) and torch.isclose(probabilities.sum(), torch.tensor(1., dtype=torch.float64))
    assert abs(float((probabilities * torch.arange(1, 33)).sum()) - 5.9086) < .0001
    data = home / "data"
    manifest = json.loads((data / "manifest.json").read_text())
    assert manifest["separator"] == "\\n"
    assert manifest["pad"] != manifest["eos"], "Legacy EOS-padded cohort is invalid for this model"
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(data / "tokenizer.json"))
    assert tokenizer.token_to_id("[PAD]") == manifest["pad"]
    keys = dict(train=set(), valid=set())
    for line in (data / "question_hashes.jsonl").read_text().splitlines():
        row = json.loads(line)
        keys[row["split"]].add(row["sha256"])
    assert not keys["train"] & keys["valid"]
    for split, size in manifest["counts"].items():
        assert len(keys[split]) == size
        ids = np.load(data / f"{split}_ids.npy", mmap_mode="r")
        lengths = np.load(data / f"{split}_lengths.npy", mmap_mode="r")
        assert ids.shape == (size, 512) and int(ids.max()) < 49153
        assert (lengths[:, 0] < lengths[:, 1]).all()
        assert (ids[:, 0] == manifest["bos"]).all()
        for i in range(0, size, 1024):
            stop = min(size, i + 1024)
            positions = np.arange(512)[None]
            eos_mask = positions == lengths[i:stop, 1:] - 1
            padding_mask = positions >= lengths[i:stop, 1:]
            assert (ids[i:stop][eos_mask] == manifest["eos"]).all()
            assert (ids[i:stop][padding_mask] == manifest["pad"]).all()
    from types import SimpleNamespace
    logits = torch.randn(2, 4, 7, requires_grad=True)
    x0, xt = torch.randint(7, (2, 4)), torch.randint(7, (2, 4))
    alpha = torch.tensor([[.2], [.8]])
    loss = upstream_nelbo(ROOT / "github/law")(
        SimpleNamespace(vocab_size=7), logits.log_softmax(-1), xt, x0,
        alpha, -.999 * torch.ones_like(alpha))
    loss.sum().backward()
    assert torch.isfinite(loss).all() and torch.isfinite(logits.grad).all()
    assert float(logits.grad.norm()) > 0
    print(json.dumps(dict(checks="passed", counts=manifest["counts"],
                          expected_rollout_depth=float((probabilities * torch.arange(1, 33)).sum()))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    main(parser.parse_args().home)
