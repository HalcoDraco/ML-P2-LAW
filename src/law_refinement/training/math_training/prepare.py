"""Build a bounded, question-disjoint TinyGSM cohort and untouched GSM8K test file."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

SEED = 433
LENGTH = 512
TRAIN_SIZE = 262144
VALID_SIZE = 2048


def question_key(question):
    return hashlib.sha256(" ".join(question.lower().split()).encode()).hexdigest()


def prepare(home, scratch, tokenizer_file=None):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from omegaconf import OmegaConf
    from tokenizers import Tokenizer, AddedToken
    data = home / "data"
    data.mkdir(exist_ok=True)
    if (data / "manifest.json").exists():
        manifest = json.loads((data / "manifest.json").read_text())
        if manifest["pad"] == manifest["eos"]:
            raise ValueError("Invalid legacy cohort: EOS was used as padding. Preserve it for audit "
                             "and prepare corrected data in a new experiment directory.")
        print((data / "manifest.json").read_text(), flush=True)
        return
    if tokenizer_file is None:
        from law_refinement.interpretability import native
        tokenizer_file = native.tokenizer_path()  # LAW_TOKENIZER_PATH or data_cache/tokenizer/tokenizer.json
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    # Match dataloader.get_tokenizer: SmolLM has no PAD; the lab adds [PAD].
    tokenizer.add_special_tokens([AddedToken("[PAD]", special=True)])
    tokenizer.save(str(data / "tokenizer.json"))
    eos = tokenizer.token_to_id("<|endoftext|>")
    pad = tokenizer.token_to_id("[PAD]")
    assert eos is not None and pad is not None and eos != pad
    from law_refinement.paths import LAB
    separator = OmegaConf.load(LAB / "configs/data/tiny-gsm.yaml").separator
    # The released YAML uses a literal backslash followed by n, NOT a newline.
    sep = tokenizer.encode(separator, add_special_tokens=False).ids
    api = HfApi()
    revisions = {name: api.dataset_info(name).sha for name in
                 ["TinyGSM/TinyGSM", "openai/gsm8k"]}
    excluded = set()
    for split in ["train", "test"]:
        rows = load_dataset("openai/gsm8k", "main", split=split,
                            revision=revisions["openai/gsm8k"])
        for row in rows:
            excluded.add(question_key(row["question"]))
        with (data / f"gsm8k_{split}.jsonl").open("w") as stream:
            for i, row in enumerate(rows):
                stream.write(json.dumps(dict(index=i, **row)) + "\n")
    arrays = {}
    for split, size in [("train", TRAIN_SIZE), ("valid", VALID_SIZE)]:
        arrays[split] = {
            "ids": np.lib.format.open_memmap(data / f"{split}_ids.npy", mode="w+",
                                              dtype="uint16", shape=(size, LENGTH)),
            "lengths": np.lib.format.open_memmap(data / f"{split}_lengths.npy", mode="w+",
                                                  dtype="uint16", shape=(size, 2)),
        }
    dataset = load_dataset("TinyGSM/TinyGSM", split="train", streaming=True,
                           revision=revisions["TinyGSM/TinyGSM"])
    dataset = dataset.shuffle(seed=SEED, buffer_size=10000)
    counts = dict(train=0, valid=0)
    skipped = dict(long=0, duplicate=0, gsm8k=0)
    seen = set()
    # Hash split prevents a repeated question appearing in both partitions.
    with (data / "question_hashes.jsonl").open("w") as hashes:
        for raw in dataset:
            q, code = raw["question"].strip(), raw["code"].strip()
            key = question_key(q)
            if key in excluded:
                skipped["gsm8k"] += 1
                continue
            if key in seen:
                skipped["duplicate"] += 1
                continue
            seen.add(key)
            split = "valid" if int(key[:8], 16) % 128 == 0 else "train"
            if counts[split] == len(arrays[split]["ids"]):
                continue
            prefix = [eos] + tokenizer.encode(q, add_special_tokens=False).ids + sep
            ids = prefix + tokenizer.encode(code, add_special_tokens=False).ids + [eos]
            if len(ids) > LENGTH:
                skipped["long"] += 1
                continue
            i = counts[split]
            arrays[split]["ids"][i] = ids + [pad] * (LENGTH - len(ids))
            arrays[split]["lengths"][i] = len(prefix), len(ids)
            hashes.write(json.dumps(dict(split=split, index=i, sha256=key)) + "\n")
            counts[split] += 1
            if sum(counts.values()) % 10000 == 0:
                print(json.dumps(dict(counts=counts, skipped=skipped)), flush=True)
            if counts == dict(train=TRAIN_SIZE, valid=VALID_SIZE):
                break
    if counts != dict(train=TRAIN_SIZE, valid=VALID_SIZE):
        raise RuntimeError(f"Insufficient unique usable examples: {counts}")
    for split in arrays.values():
        for array in split.values():
            array.flush()
    manifest = dict(counts=counts, skipped=skipped, revisions=revisions, seed=SEED,
                    length=LENGTH, eos=eos, bos=eos, pad=pad, separator=separator, train_on_pad=True,
                    split="question SHA256 mod128=0 held out; exclude GSM8K question matches",
                    original_checkpoint="alignment-20261207-164259/source/assets/math.ckpt")
    manifest["sha256"] = {}
    for path in data.iterdir():
        if path.is_file():
            with path.open("rb") as stream:
                manifest["sha256"][path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    (data / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, help="SmolLM tokenizer.json")
    args = parser.parse_args()
    os.environ["HF_HOME"] = str(args.scratch / "hf_cache")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    args.home.mkdir(exist_ok=True, parents=True)
    prepare(args.home, args.scratch, args.tokenizer)
