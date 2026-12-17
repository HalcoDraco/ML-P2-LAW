"""On-policy GSM8K drafts. Keep one detached c_m per example until the m+1 update."""

import ast
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
import json
import math
from pathlib import Path
import random

import torch

from .teacher import number, correct, split_function


@dataclass
class Question:
    text: str
    prefix: list[int]
    gold: float
    reference: str = ""


@dataclass
class Draft:
    question: Question
    step: int
    code: str
    value: float | None
    tokens: torch.Tensor
    carry: torch.Tensor | None
    rank: int = 0


def questions(path: Path, tokenizer, manifest, dev_size, dev_file=None):
    """Split by normalized question before any teacher calls. Seed independent of training."""
    sep = tokenizer.encode(manifest["separator"], add_special_tokens=False).ids

    def read(file):
        result = {}
        for line in file.read_text().splitlines():
            row = json.loads(line)
            q = row["question"].strip()
            prefix = [manifest["bos"], *tokenizer.encode(q, add_special_tokens=False).ids, *sep]
            if len(prefix) >= manifest["length"]:
                continue
            gold = float(str(row["answer"]).split("####")[-1].replace(",", "").strip())
            result[" ".join(q.lower().split())] = Question(q, prefix, gold, row["answer"])
        return result

    pool = read(path)
    if dev_file:
        dev = read(dev_file)
        for key in dev:
            pool.pop(key, None)
        return list(pool.values()), list(dev.values())
    rows = list(pool.values())
    random.Random(433).shuffle(rows)
    return rows[dev_size:], rows[:dev_size]


def sigma(grid, steps):
    return -(0.001 + 0.999 * (1 - grid[steps])).log()


def replace_draft(rank, mode, rng):
    """Keep one numeric position, with a log-weighted reservoir for ranks >= 3."""
    if rank == 1:
        return True
    if rank == 2:
        return mode >= 0.1
    if mode < 0.6:
        return False
    return rank == 3 or rng.random() < math.log1p(1 / rank) / math.log((rank + 1) / 3)


@torch.no_grad()
def generate(net, rows, tokenizer, trajectory, grid, checks, temperature, seed, *, all_states=False):
    """Preselect a late pass per row, or use legacy numeric sampling. Checks are evaluation only."""
    device = grid.device
    rng = torch.Generator(device=device).manual_seed(seed)
    xt = torch.randint(net.vocab_embed.matrix.shape[0], (len(rows), 512), device=device, generator=rng)
    sizes = torch.tensor([len(q.prefix) for q in rows], device=device)
    for i, q in enumerate(rows):
        xt[i, : len(q.prefix)] = torch.tensor(q.prefix, device=device)
    valid = torch.arange(512, device=device)[None] >= sizes[:, None]
    state = trajectory(xt, valid, True, None)
    pending = set(range(len(rows)))
    sample = checks is None
    last = len(grid) - 2 if sample else checks[-1]
    result = [None] * len(rows)
    sampler = random.Random(seed)
    chosen = None
    if all_states and sample:
        # A pass m consumes the m-1 clock entry. Reserve pass m+1 for training.
        n = len(grid) - 1
        chosen = [sampler.randrange(max(1, n // 2), n) for _ in rows]
        last = max(chosen)
    modes = [sampler.random() for _ in rows]
    ranks = [0] * len(rows)
    for step in range(1, last + 1):
        # Same grid as LAWSampler: N+1 points, condition pass m at index m-1.
        log_p, state = net.forward_law(
            state,
            sigma(grid, step - 1).expand(len(rows)),
            prediction_grad=False,
            return_carry=step < len(grid) - 1,
            carry_temperature=temperature,
        )
        if chosen is not None:
            indices = [i for i, m in enumerate(chosen) if m == step]
            if indices:
                ids = log_p[indices].argmax(-1).tolist()
                for i, tokens in zip(indices, ids):
                    q = rows[i]
                    code = tokenizer.decode(tokens[len(q.prefix):], skip_special_tokens=True)
                    result[i] = Draft(q, step, code, number(code), xt[i], state.carry[i].clone())
        elif sample or step in checks:
            ids = log_p.argmax(-1).tolist()
            for i in sorted(pending):
                q = rows[i]
                code = tokenizer.decode(ids[i][len(q.prefix) :], skip_special_tokens=True)
                value = number(code)
                if value is None:
                    if step == last and result[i] is None:
                        result[i] = Draft(q, step, code, None, xt[i], None)
                    continue
                ranks[i] += 1
                if sample and not replace_draft(ranks[i], modes[i], sampler):
                    continue
                carry = state.carry[i].clone() if state is not None else None
                result[i] = Draft(q, step, code, value, xt[i], carry, ranks[i])
                if not sample or modes[i] < 0.1 or (modes[i] < 0.6 and ranks[i] == 2):
                    pending.remove(i)
        del log_p
        if not pending:
            break
    return result


def body(code):
    """Compare the calculation, excluding the copied question and formatting."""
    fn = ast.parse(code).body[0]
    start = int(ast.get_docstring(fn) is not None)
    return "\n".join(ast.unparse(stmt) for stmt in fn.body[start:])


def token_edits(before, after):
    """Levenshtein distance on the actual SmolLM token IDs."""
    i = 0
    while i < min(len(before), len(after)) and before[i] == after[i]:
        i += 1
    before, after = before[i:], after[i:]
    while before and after and before[-1] == after[-1]:
        before.pop()
        after.pop()
    row = list(range(len(after) + 1))
    for i, x in enumerate(before, 1):
        new = [i]
        for j, y in enumerate(after, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j-1] + (x != y)))
        row = new
    return row[-1]


def restore_spacing(draft, code):
    """Retain the draft's blank lines if both bodies have the same number of code lines."""
    _, _, original = split_function(draft)
    head, _, repaired = split_function(code)
    lines = [line for line in repaired.splitlines() if line.strip()]
    if len(lines) != sum(bool(line.strip()) for line in original.splitlines()):
        return code
    it = iter(lines)
    result = head + '\n'.join(next(it) if line.strip() else line for line in original.splitlines())
    try:
        return result if ast.dump(ast.parse(code)) == ast.dump(ast.parse(result)) else code
    except SyntaxError:
        return code


def position_changes(a, b):
    """Count unequal slots after aligning starts, including the unmatched tail."""
    return sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))


def format_repair(draft, code, tokenizer, prefix, eos, pad):
    """Recover blank lines only if the AST is identical and both distances do not increase."""
    alt = restore_spacing(draft, code)
    if alt == code:
        return code
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids
    candidate = encode(alt)
    if (prefix + len(candidate) + 1 > 512 or set(candidate) & {eos, pad}
            or tokenizer.decode(candidate, skip_special_tokens=False) != alt):
        return code
    original, raw = encode(draft), encode(code)
    if (token_edits(original, candidate) <= token_edits(original, raw)
            and position_changes(original, candidate) <= position_changes(original, raw)):
        return alt
    return code


def added_literals(draft, code):
    def constants(src):
        return Counter(n.value for n in ast.walk(ast.parse(src))
                       if isinstance(n, ast.Constant) and type(n.value) in (int, float))
    return constants(code) - constants(draft)


def no_number_reason(code):
    """Coarse diagnostic after the arithmetic verifier returns None."""
    if not code.strip():
        return "empty"
    try:
        module = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return "syntax"
    if len(module.body) != 1 or not isinstance(module.body[0], ast.FunctionDef):
        return "structure"
    if not isinstance(module.body[0].body[-1], ast.Return):
        return "missing_return"
    return "runtime_or_unsupported"


def targets(drafts, tokenizer, teacher, eos, min_similarity, max_edits=24, *, minimal=False, all_states=False):
    """Preserve correct drafts. Verify every candidate, even when the input cannot parse."""
    minimal = minimal or all_states
    keep, wrong = [], []
    invalid = [d for d in drafts if d.value is None]
    for d in drafts:
        if d.value is not None:
            (keep if correct(d.value, d.question.gold) else wrong).append(d)
    plans = [(d, d.code) for d in keep]
    numeric_wrong = len(wrong)
    if all_states:
        wrong.extend(invalid)
    pairs = [(d.question.text, d.code, d.question.reference) if minimal
             else (d.question.text, d.code) for d in wrong]
    answers = teacher.repair(pairs) if wrong else []
    invalid_verified = 0
    for d, code in zip(wrong, answers):
        if not correct(number(code, repair=True), d.question.gold):
            continue
        if d.value is None:
            # A broken program has no reliable AST for comparing its calculation.
            # Reject literal shortcuts even if the input is unparseable.
            if d.question.gold in added_literals("", code):
                continue
            invalid_verified += 1
            plans.append((d, code))
            continue
        if minimal:
            if d.question.gold in added_literals(d.code, code):
                continue
            code = format_repair(d.code, code, tokenizer, len(d.question.prefix), eos,
                                 tokenizer.token_to_id("[PAD]"))
        if SequenceMatcher(None, body(d.code), body(code), autojunk=False).ratio() >= min_similarity:
            plans.append((d, code))
    examples, edits, shifts = [], [], []
    invalid_edits = []
    for d, code in plans:
        ids = tokenizer.encode(code, add_special_tokens=False).ids
        if (len(d.question.prefix) + len(ids) + 1 > 512
                or set(ids).intersection((eos, tokenizer.token_to_id("[PAD]")))
                or tokenizer.decode(ids, skip_special_tokens=False) != code):
            continue
        if code != d.code:
            before = tokenizer.encode(d.code, add_special_tokens=False).ids
            distance = token_edits(before, ids)
            if d.value is not None and distance > max_edits:
                continue
            if d.value is None:
                invalid_edits.append(distance)
            edits.append(distance)
            shifts.append(position_changes(before, ids))
        examples.append((d, ids + [eos]))
    return examples, dict(
        drafts=len(drafts),
        numeric=len(keep) + numeric_wrong,
        nonnumeric=len(invalid),
        nonnumeric_reasons=dict(Counter(no_number_reason(d.code) for d in invalid)),
        nonnumeric_verified=invalid_verified,
        nonnumeric_repaired=len(invalid_edits),
        nonnumeric_edits=invalid_edits,
        wrong=len(wrong),
        preserved=len(examples) - len(edits),
        repaired=len(edits),
        token_edits=edits,
        changed_positions=shifts,
        rejected=len(drafts) - len(examples),
    )


def revision_loss(net, trajectory, grid, examples):
    """One differentiable next pass. Average CE per program, including EOS, excluding PAD."""
    xt = torch.stack([d.tokens for d, _ in examples])
    carry = torch.stack([d.carry for d, _ in examples])
    steps = torch.tensor([d.step for d, _ in examples], device=xt.device)
    starts = torch.tensor([len(d.question.prefix) for d, _ in examples], device=xt.device)
    valid = torch.arange(xt.size(1), device=xt.device)[None] >= starts[:, None]
    state = trajectory(xt, valid, True, None, carry=carry)
    log_p, _ = net.forward_law(state, sigma(grid, steps), prediction_grad=True, return_carry=False)
    labels = torch.full_like(xt, -100)
    for i, (d, ids) in enumerate(examples):
        j = len(d.question.prefix)
        labels[i, j : j + len(ids)] = torch.tensor(ids, device=xt.device)
    ce = torch.nn.functional.nll_loss(
        log_p.float().flatten(0, 1), labels.flatten(), reduction="none"
    ).view_as(labels)
    return (ce.sum(1) / (labels != -100).sum(1)).sum()
