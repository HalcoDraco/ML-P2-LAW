"""Native LAW adaptation: paired states, complete budgets, and held-clock controls."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
import fcntl
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch

from law_refinement.interpretability import LAB
from law_refinement.interpretability.runtime import Task
from law_refinement.interpretability.revision.data import digest, pairing, write


def compressed(path, value):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
    tmp.replace(path)


def read_compressed(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def save_anchor(path, value):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


@contextmanager
def locked(path):
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@lru_cache(maxsize=25000)
def grade_code(code):
    from law_refinement.interpretability.grading import judged
    answer, status = judged(code)
    if answer is not None and not math.isfinite(float(answer)):
        return None, "nonfinite"
    return answer, status


class Recorder:
    def __init__(self, task):
        self.task, self.bank = task, {}

    def evaluate(self, ids, row, prefix):
        from law_refinement.interpretability.grading import sb
        if self.task.task == "math":
            from law_refinement.interpretability import native as mac
            code = mac.decode(ids[prefix:], self.task.tokenizer)
            key = hashlib.sha256(code.encode()).hexdigest()
            self.bank.setdefault(key, code)
            answer, status = grade_code(code)
            correct = bool(sb._numbers_equal(answer, row["gold"]))
            return dict(output_id=key, answer=answer, status=status, correct=correct)
        tokens = ids[prefix:].tolist()
        key = hashlib.sha256(bytes(tokens)).hexdigest()
        self.bank.setdefault(key, tokens)
        result = self.task.evaluate(ids, row, prefix)
        return dict(output_id=key, **result)


def start_state(task, rows, steps, seed, anchors=None, held=None):
    state, lengths = task.initial(rows, steps, seed)
    if held is not None:
        # Different source rows may have different recorded clocks in future protocols.
        if len(set(held)) != 1:
            raise ValueError("A held-clock batch must share the same source clock")
        state.timesteps.fill_(held[0])
    if anchors is not None:
        carry = task.net.vocab_embed.renormalize(task.net.vocab_embed(state.xt)).clone()
        for i, (anchor, length) in enumerate(zip(anchors, lengths.tolist())):
            tail = anchor["carry"]
            available = task.length - length
            if anchor["active_tokens"] > available:
                raise ValueError("Inherited program would be truncated")
            n = min(available, len(tail))
            carry[i, length:length + n] = tail[:n].to(task.device)
        state.trajectory = replace(state.trajectory, carry=carry)
    return state, lengths


@torch.inference_mode()
def rollout(task, rows, steps, seed, recorder, anchors=None, held=None):
    state, lengths = start_state(task, rows, steps, seed, anchors, held)
    initial = state.xt.clone()
    prefix_mask = torch.arange(task.length, device=task.device)[None] < lengths[:, None]
    expected_prefix = task.net.vocab_embed.renormalize(task.net.vocab_embed(initial))
    captured, traces = {}, [[] for _ in rows]

    def hook(_module, _args, logits):
        captured["ids"] = logits.argmax(-1)
        if state.step_idx == steps - 1:
            captured["last_logits"] = logits

    handle = task.net.output_layer.register_forward_hook(hook)
    started = time.monotonic()
    try:
        while not state.done:
            before = state.trajectory.carry
            if before is None:
                before = expected_prefix
            assert torch.equal(before[prefix_mask], expected_prefix[prefix_mask])
            t = float(state.timesteps[state.step_idx])
            task.sampler.step(task.model, state)
            ids = torch.where(prefix_mask, initial, captured["ids"])
            after = state.trajectory.carry if not state.done else task.net._build_carry(
                captured["last_logits"], None, initial,
                carry_representation="expected_embedding", temperature=task.temperature,
                detach=True, x0=initial, valid_tokens=(~prefix_mask).long())
            assert torch.equal(after[prefix_mask], expected_prefix[prefix_mask])
            positions = torch.arange(task.length, device=task.device)[None]
            if task.task == "math":
                endings = torch.where((ids == task.eos) & ~prefix_mask, positions, task.length).min(-1).values
                active_lengths = torch.minimum(endings + 1, torch.full_like(endings, task.length)) - lengths
            else:
                active_lengths = task.length - lengths
            active_mask = ~prefix_mask & (positions < (lengths + active_lengths)[:, None])
            numer = (((after - before).float().square().sum(-1)) * active_mask).sum(-1).sqrt()
            denom = ((before.float().square().sum(-1)) * active_mask).sum(-1).sqrt().clamp_min(1e-8)
            deltas = (numer / denom).cpu().tolist()
            active_counts = active_lengths.cpu().tolist()
            values = ids.cpu()
            for i, (row, length) in enumerate(zip(rows, lengths.tolist())):
                result = recorder.evaluate(values[i], row, length)
                result.update(step=state.nfe, t=t, carry_relative_change=deltas[i], active_tokens=active_counts[i])
                traces[i].append(result)
        assert torch.equal(state.xt, ids), "Readout differs from native final decoding"
        packets = []
        for i, length in enumerate(lengths.tolist()):
            packets.append(dict(carry=after[i, length:].cpu().clone(), prefix=length,
                                active_tokens=traces[i][-1]["active_tokens"], last_t=traces[i][-1]["t"],
                                output_id=traces[i][-1]["output_id"]))
        return traces, packets, time.monotonic() - started
    finally:
        handle.remove()


def stamp(path, payload):
    return dict(file=path.name, sha256=digest(path), **payload)


def select_sources(task, candidates, protocol, output, scratch, batch_size, recorder):
    folder = scratch / "screen"
    folder.mkdir(exist_ok=True)
    anchors = scratch / "anchors"
    anchors.mkdir(exist_ok=True)
    selected, screened = [], 0
    index = []
    for start in range(0, len(candidates), batch_size):
        if len(selected) >= protocol["target"]:
            break
        rows = candidates[start:start + batch_size]
        path = folder / f"batch_{start:05d}.json.gz"
        recorder.bank = {}
        if path.exists():
            saved = read_compressed(path)
            assert saved["ids"] == [r["id"] for r in rows]
        else:
            traces, packets, seconds = rollout(task, rows, protocol["source_steps"],
                                                protocol["seed"], recorder)
            results = []
            for row, trace, packet in zip(rows, traces, packets):
                stable = len({r["output_id"] for r in trace[-protocol["stable_last"]:]}) == 1
                capacity = min(task.length - len(task.prompt(v)) for v in row["variants"])
                eligible = bool(trace[-1]["correct"] and stable and packet["active_tokens"] <= capacity)
                if eligible:
                    save_anchor(anchors / (row["id"] + ".pt"), packet)
                results.append(dict(id=row["id"], correct=trace[-1]["correct"], stable=stable,
                                    eligible=eligible, trace=trace))
            saved = dict(ids=[r["id"] for r in rows], results=results, answers=recorder.bank,
                         seconds=seconds)
            compressed(path, saved)
        for row, result in zip(rows, saved["results"]):
            if result["eligible"] and len(selected) < protocol["target"]:
                if not (anchors / (row["id"] + ".pt")).exists():
                    raise RuntimeError("Completed screen is missing its exact carry anchor")
                selected.append(row)
        screened += len(rows)
        index.append(stamp(path, dict(screened=screened)))
        write(output / "status.json", dict(phase="screening", screened=screened,
              selected=len(selected), target=protocol["target"], updated=time.time()))
        print("SCREEN", task.task, screened, len(selected), flush=True)
    write(output / "screen_index.json", index)
    return selected, screened


def branch_configs(protocol):
    return [(clock, steps, arm) for clock, budgets in
            [("restart", protocol["budgets"]), ("hold", [max(protocol["budgets"])])]
            for steps in budgets for arm in ["reuse", "fresh"]]


def run(args):
    output, scratch = Path(args.output), Path(args.scratch)
    output.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(Path(args.protocol).read_text())
    identity = dict(protocol_sha256=digest(args.protocol), cases_sha256=digest(args.cases),
                    checkpoint_sha256=digest(args.checkpoint), batch_size=args.batch_size,
                    worker_sha256=digest(__file__), sampler_sha256=digest(LAB / "samplers.py"))
    if (output / "identity.json").exists():
        assert json.loads((output / "identity.json").read_text()) == identity, "Resume identity mismatch"
    else:
        write(output / "identity.json", identity)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    task = Task(args.task, args.device, args.checkpoint, protocol["temperature"])
    recorder = Recorder(task)
    data = json.loads(Path(args.cases).read_text())
    candidates, rejected = [], []
    for row in data["cases"]:
        lengths = [len(task.prompt(row)), *[len(task.prompt(v)) for v in row["variants"]]]
        if args.task == "math" and max(lengths) > protocol["math_max_prompt"]:
            rejected.append(row["id"])
        else:
            candidates.append(row)
    write(output / "input_filter.json", dict(rejected_prompt_length=rejected,
          available=len(candidates), dataset_provenance=data["provenance"]))
    selected, screened = select_sources(task, candidates, protocol, output, scratch,
                                         args.batch_size, recorder)
    links = pairing(selected, lambda r: len(task.prompt(r)))
    cases = []
    for i, row in enumerate(selected):
        j, block = links[i]
        edits = row["variants"] + [dict(selected[j], kind="unrelated"), dict(row, kind="unchanged")]
        # Remove nested variants from the endpoint problem specification.
        edits = [{k: v for k, v in edit.items() if k != "variants"} for edit in edits]
        cases.append(dict(source=row, block=block, unrelated_target=selected[j]["id"], variants=edits))
    write(output / "cohort.json", dict(screened=screened, selected=len(cases), target=protocol["target"],
          shortfall=max(0, protocol["target"] - len(cases)), cases=cases))
    configurations = branch_configs(protocol)
    total = len(cases) * len(cases[0]["variants"]) * sum(c[1] for c in configurations)
    completed, started, index = 0, time.monotonic(), []
    batches = scratch / "branches"
    batches.mkdir(exist_ok=True)
    for start in range(0, len(cases), args.batch_size):
        group = cases[start:start + args.batch_size]
        anchor = [torch.load(scratch / "anchors" / (r["source"]["id"] + ".pt"),
                             map_location="cpu", weights_only=True) for r in group]
        for vindex in range(len(group[0]["variants"])):
            kind = group[0]["variants"][vindex]["kind"]
            rows = []
            for case in group:
                row = dict(case["variants"][vindex])
                row["source_index"] = case["source"]["source_index"]
                rows.append(row)
            seed = protocol["seed"] + 10000000 + int(hashlib.sha256(kind.encode()).hexdigest()[:6], 16)
            for clock, steps, arm in configurations:
                path = batches / f"b{start:04d}_{kind}_{clock}_{steps}_{arm}.json.gz"
                if not path.exists():
                    recorder.bank = {}
                    fits = [a["active_tokens"] <= task.length - len(task.prompt(r))
                            for a, r in zip(anchor, rows)]
                    active = [i for i in range(len(rows)) if fits[i] or arm == "fresh"]
                    traces, _, seconds = rollout(task, [rows[i] for i in active], steps, seed, recorder,
                        anchors=[anchor[i] for i in active] if arm == "reuse" else None,
                        held=[anchor[i]["last_t"] for i in active] if clock == "hold" else None) if active else ([], [], 0.)
                    records = []
                    for i, trace in zip(active, traces):
                        source = group[i]["source"]
                        for r in trace:
                            r["same_original_output"] = r["output_id"] == anchor[i]["output_id"]
                            if task.task == "math":
                                from law_refinement.interpretability.grading import sb
                                r["old_answer_retained"] = bool(sb._numbers_equal(r["answer"], source["gold"]))
                        records.append(dict(id=source["id"], block=group[i]["block"],
                            previous_pilot=source.get("previous_pilot", False),
                            prompt_delta=len(task.prompt(rows[i])) - anchor[i]["prefix"],
                            target_id=group[i]["unrelated_target"] if kind == "unrelated" else None,
                            trace=trace))
                    compressed(path, dict(kind=kind, clock=clock, budget=steps, arm=arm,
                        records=records, answers=recorder.bank, seconds=seconds,
                        truncated_sources=[group[i]["source"]["id"] for i in range(len(rows)) if not fits[i]]))
                completed += len(group) * steps
                index.append(stamp(path, {}))
            elapsed = time.monotonic() - started
            write(output / "branch_index.json", index)
            write(output / "status.json", dict(phase="adaptation", selected=len(cases),
                  completed_sample_passes=completed, total_sample_passes=total,
                  elapsed_seconds=elapsed, rough_remaining_seconds=elapsed * (total - completed) / max(1, completed),
                  updated=time.time(), kind=kind, source_batch=start))
            print("ADAPT", task.task, kind, start, completed, total, flush=True)
    from law_refinement.interpretability.revision.summarize import summarize
    summarize(output, scratch, protocol)
    write(output / "status.json", dict(phase="complete", selected=len(cases), screened=screened,
          shortfall=max(0, protocol["target"] - len(cases)), updated=time.time()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["math", "sudoku", "maze"], required=True)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--scratch", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    with locked(Path(args.output) / "worker.lock"):
        run(args)
