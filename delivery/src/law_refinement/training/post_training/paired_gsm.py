"""Summarize matched GSM8K outcomes with paired bootstrap and exact McNemar."""
import argparse
import csv
from math import comb
from pathlib import Path

import numpy as np

from law_refinement.paths import OUTPUTS


def compare(base, candidate):
    a = np.asarray(base) == "1"
    b = np.asarray(candidate) == "1"
    assert a.shape == b.shape and a.size > 0
    gains, losses = int((b & ~a).sum()), int((a & ~b).sum())
    n, discordant = len(a), gains + losses
    p = min(1., 2 * sum(comb(discordant, i) for i in range(min(gains, losses)+1)) / 2**discordant)
    # Each sampled problem contributes +1, -1 or 0. These counts suffice
    # for the exact same bootstrap distribution as resampling paired rows.
    rng = np.random.default_rng(433)
    g, l, _ = rng.multinomial(n, [gains/n, losses/n, 1-discordant/n], size=100000).T
    lo, hi = np.percentile(100*(g-l)/n, [2.5, 97.5])
    return dict(n=n, base=int(a.sum()), hits=int(b.sum()), accuracy_pct=round(100*b.mean(), 4),
                gains=gains, losses=losses, delta_pp=round(100*(gains-losses)/n, 4),
                lower_pp=round(lo, 4), upper_pp=round(hi, 4), p_exact=p,
                base_no_number=base.count("X"), no_number=candidate.count("X"))


def collect(logs, split, arms):
    n = dict(confirm=741, test=1319)[split]
    flags = {arm: [None]*n for arm in arms}
    hashes = {}
    for log in logs:
        text = log.read_text()
        assert f"FINISHED {split} " in text
        for line in text.splitlines():
            if line.startswith("start "):
                _, arm, digest = line.split()
                assert hashes.setdefault(arm, digest) == digest
            if line.startswith("RESULT "):
                _, arm, start, labels = line.split()
                assert set(labels) <= set("01X")
                for i, label in enumerate(labels, int(start)):
                    assert flags[arm][i] is None
                    flags[arm][i] = label
    assert set(hashes) == set(arms) and len(set(hashes.values())) == len(arms)
    assert all(None not in col for col in flags.values())
    return flags, hashes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["test","confirm"])
    p.add_argument("logs", nargs="+", type=Path)
    p.add_argument("--winner", choices=["05","10","25"])
    args = p.parse_args()
    if (args.split == "test") != bool(args.winner):
        p.error("Only the final test requires --winner")
    arms = ["base"] + ([args.winner] if args.winner else ["05","10","25"])
    flags, hashes = collect(args.logs, args.split, arms)
    result = OUTPUTS / 'training' / 'post_training'  # the shipped copies are in results/training/post_training/
    result.mkdir(parents=True, exist_ok=True)
    with (result / f"gsm_{args.split}_paired.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", *arms])
        w.writerows((i, *v) for i, v in enumerate(zip(*flags.values(), strict=True)))
    scores = []
    for arm in arms[1:]:
        row = dict(arm=arm, **compare(flags["base"],flags[arm]))
        print(row)
        scores.append(dict(**row, base_sha256=hashes["base"], sha256=hashes[arm]))
    with (result / f"gsm_{args.split}_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=scores[0])
        w.writeheader()
        w.writerows(scores)
    if args.split == "confirm":
        print("Selected", max(scores,key=lambda r:r["hits"])["arm"])


if __name__ == "__main__":
    main()
