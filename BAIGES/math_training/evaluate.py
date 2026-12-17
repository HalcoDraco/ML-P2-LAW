"""Paired GSM8K execution accuracy, with the released sampler and numeric grader."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def grade_worker():
    import resource
    # Bound pathological generated programs in a disposable process.
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
    sys.path.insert(0, str(ROOT / "github/law"))
    sys.dont_write_bytecode = True
    import sandbox_gsm8k as sandbox
    row = json.load(sys.stdin)
    correct = bool(sandbox.evaluate_samples(row["code"], row["answer"], timeout_s=1.))
    print(json.dumps(dict(correct=correct, status="graded")))


def grade(row):
    try:
        result = subprocess.run([sys.executable, str(Path(__file__)), "--grade"],
                    input=json.dumps(row), capture_output=True, text=True, timeout=5,
                    env={**__import__("os").environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
        if result.returncode:
            return dict(correct=False, status="grader_exit_" + str(result.returncode))
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        return dict(correct=False, status="timeout")


def decode_program(ids, tokenizer):
    """Match main._sample_gsm8k: remove special tokens without truncating at EOS."""
    return tokenizer.decode(ids.tolist(), skip_special_tokens=True)


def evaluate(home, checkpoint, output, budgets, batch=16, data_path=None, compare_eos=False):
    import numpy as np
    import torch
    from tokenizers import Tokenizer
    from BAIGES.interpretability import native
    from train import write_json
    backbone, sampler_type = native.import_law()
    from samplers import sample_categorical
    model = native.Model(native.read_checkpoint(checkpoint), backbone)
    model.device = torch.device("cuda")
    model.backbone.to(model.device).eval().requires_grad_(False)
    torch.set_autocast_cache_enabled(False)
    torch.set_float32_matmul_precision("high")
    tokenizer = Tokenizer.from_file(str(home / "data/tokenizer.json"))
    manifest = json.loads((home / "data/manifest.json").read_text())
    dataset = data_path if data_path is not None else home / "data/gsm8k_test.jsonl"
    rows = [json.loads(line) for line in dataset.read_text().splitlines()]
    assert rows and (data_path is not None or len(rows) == 1319)
    eos = manifest["eos"]
    sep = tokenizer.encode(manifest["separator"], add_special_tokens=False).ids
    prefixes = [[manifest["bos"], *tokenizer.encode(row["question"].strip(), add_special_tokens=False).ids,
                 *sep] for row in rows]
    if any(len(p) >= 512 for p in prefixes):
        raise ValueError("A GSM8K prompt leaves no room for generation")
    with checkpoint.open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    output.mkdir(exist_ok=True)
    summary = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for nfe in budgets:
            destination = output / f"nfe{nfe}.jsonl"
            old = ([json.loads(line) for line in destination.read_text().splitlines()]
                   if destination.exists() else [])
            if old and any(row["checkpoint_sha256"] != checkpoint_hash or
                           row.get("decode_protocol") != "lab_all_generated_slots" or
                           (compare_eos and "legacy_correct" not in row) for row in old):
                raise ValueError("Evaluation output belongs to different weights or decoding protocol")
            completed = len(old) // 2
            if completed != len(rows) and completed % batch:
                # Recompute only the incomplete batch after an interrupted write.
                completed = completed // batch * batch
                old = old[:completed * 2]
                destination.write_text("".join(json.dumps(row) + "\n" for row in old))
            results = list(old)
            started = time.monotonic()
            for start in range(completed, len(rows), batch):
                end = min(start + batch, len(rows))
                lengths = torch.tensor([len(p) for p in prefixes[start:end]], device="cuda")
                prefix = torch.full((end - start, int(lengths.max())), eos, dtype=torch.long, device="cuda")
                for j, tokens in enumerate(prefixes[start:end]):
                    prefix[j, :len(tokens)] = torch.tensor(tokens, device="cuda")
                # Independent per-question priors, shared across models and NFE.
                initial = torch.stack([torch.randint(model.vocab_size, (512,),
                    generator=torch.Generator().manual_seed(733 + i * 1009)) for i in range(start, end)]).cuda()
                model.prior_sample = lambda *shape: initial.clone()
                sampler = sampler_type(steps_policy="full", noise_removal="greedy",
                                       temperature_schedule=lambda _: 1.)
                captured = {}

                def final_logits(_module, _inputs, logits):
                    captured["logits"] = logits

                handle = model.backbone.output_layer.register_forward_hook(final_logits)
                with torch.inference_mode():
                    state = sampler.init_state(model, end - start, num_steps=nfe,
                                               prefix_tokens=prefix, prefix_lengths=lengths)
                    while not state.done:
                        sampler.step(model, state)
                    greedy = state.xt.clone()
                    torch.manual_seed(933 + start + nfe * 100003)
                    # Exactly the sampler's final categorical draw on exp(log_softmax).
                    probabilities = captured["logits"][:, state.start_idx:].log_softmax(-1).exp()
                    categorical = greedy.clone()
                    categorical[:, state.start_idx:] = sample_categorical(probabilities)
                    # Restore each true prompt, including prompts longer than the batch minimum.
                    for j, tokens in enumerate(prefixes[start:end]):
                        categorical[j, :len(tokens)] = prefix[j, :len(tokens)]
                handle.remove()
                decoded = []
                for j, i in enumerate(range(start, end)):
                    for decoder, ids in [("greedy", greedy), ("ancestral", categorical)]:
                        tokens = ids[j, lengths[j]:].cpu()
                        code = decode_program(tokens, tokenizer)
                        decoded.append(dict(index=i, decoder=decoder, code=code, answer=rows[i]["answer"],
                                            source_index=rows[i].get("source_index", i),
                                            nfe=nfe, checkpoint_sha256=checkpoint_hash,
                                            decode_protocol="lab_all_generated_slots"))
                        if compare_eos:
                            decoded[-1]["legacy_code"] = native.decode(tokens, tokenizer)
                grades = list(pool.map(grade, decoded))
                if compare_eos:
                    legacy = list(pool.map(grade, [dict(code=row["legacy_code"], answer=row["answer"])
                                                   for row in decoded]))
                    for row, result in zip(decoded, legacy):
                        row.update(legacy_correct=result["correct"], legacy_status=result["status"])
                with destination.open("a") as stream:
                    for row, result in zip(decoded, grades):
                        row.update(result)
                        results.append(row)
                        stream.write(json.dumps(row) + "\n")
                print(json.dumps(dict(event="evaluation", checkpoint=output.name, nfe=nfe,
                                      completed=end, total=len(rows))), flush=True)
                del captured, probabilities, greedy, categorical, state
            counts = {}
            for decoder in ["greedy", "ancestral"]:
                subset = [row for row in results if row["decoder"] == decoder]
                assert [row["index"] for row in subset] == list(range(len(rows)))
                counts[decoder] = dict(correct=sum(row["correct"] for row in subset), total=len(rows),
                                       accuracy=np.mean([row["correct"] for row in subset]).item())
            summary[str(nfe)] = counts
            write_json(output / "summary.json", dict(checkpoint_sha256=checkpoint_hash,
                       results=summary, latest_budget_seconds=time.monotonic() - started))
    return summary


if __name__ == "__main__":
    if "--grade" in sys.argv:
        grade_worker()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--home", type=Path, required=True)
        parser.add_argument("--checkpoint", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--budgets", type=int, nargs="+", default=[8, 32, 64, 512])
        args = parser.parse_args()
        evaluate(args.home, args.checkpoint, args.output, args.budgets)
