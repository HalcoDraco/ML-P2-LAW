"""Freeze labelled input edits without inspecting model predictions."""

import argparse
import os
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

from law_refinement.interpretability import LAB, ROOT, PROTOCOLS
from law_refinement.interpretability.variants import sudoku_case, maze_case


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def math_cases(root):
    plus_path = Path(os.environ["LAW_GSMPLUS_PATH"]) if os.environ.get("LAW_GSMPLUS_PATH") else root / "data_cache/gsmplus-test.jsonl"
    original_path = LAB / "data/gsm8k_test.json"
    variants = {}
    for line in plus_path.open():
        r = json.loads(line)
        variants.setdefault(r["seed_question"].strip(), {})[r["perturbation_type"]] = r
    history = json.loads((PROTOCOLS / "cohort_history.json").read_text())
    previous = set(history["math_pilot_ids"])
    excluded = set(history["reserved_math_questions"])
    rows = []
    for i, r in enumerate(json.loads(original_path.read_text())):
        question = r["prompt"].strip()
        if question in excluded:
            continue
        gold = float(r["response_ground_truth"].rsplit("####", 1)[1].strip().replace(",", ""))
        family = variants.get(question, {})
        edits = []
        for category, kind in [("numerical substitution", "numbers"),
                               ("adding operation", "operation"),
                               ("problem understanding", "paraphrase")]:
            v = family.get(category)
            if v is None:
                break
            answer = float(str(v["answer"]).replace(",", ""))
            if (kind == "paraphrase") != (answer == gold):
                break
            edits.append(dict(kind=kind, question=v["question"].strip(), gold=answer,
                              label_source="GSM-Plus:" + category))
        if len(edits) == 3:
            rows.append(dict(id=f"gsm8k_{i}", family=f"gsm8k_{i}", source_index=i,
                             question=question, gold=gold, variants=edits,
                             previous_pilot=f"test_{i}" in previous,
                             label_source="GSM8K published answer"))
    return rows, dict(original_sha256=digest(original_path), gsmplus_sha256=digest(plus_path),
                      reserved_questions=len(excluded), labels="Published numeric references; not independently reannotated")


def prepare(task, output, root=ROOT, maze_source=None, sudoku_limit=1600):
    path = Path(output) / (task + ".json")
    if path.exists():
        existing = json.loads(path.read_text())
        print("FROZEN_DATA_REUSED", task, len(existing["cases"]), flush=True)
        return path
    provenance = dict(task=task, selection="Input validity only; no model outcomes")
    if task == "math":
        rows, details = math_cases(root)
        provenance.update(details)
    elif task == "sudoku":
        rows = []
        # A disjoint seed range from the earlier pilot and geometry cohorts.
        for index in range(sudoku_limit):
            try:
                row = sudoku_case(880000 + index)
            except ValueError:
                continue
            if row:
                row.update(source_index=index, family=row["id"], previous_pilot=False)
                for v in row["variants"]:
                    v["kind"] = "symmetry" if v["kind"] == "digit_renaming" else "local_clues"
                rows.append(row)
            if index % 100 == 0:
                print("PREPARE_SUDOKU", index, len(rows), flush=True)
        provenance.update(generator="Lab fill + independent uniqueness; local trade preserves clue locations",
                          attempts=sudoku_limit, seed_start=880000)
    else:
        maze_source = Path(maze_source)
        records = json.loads(maze_source.read_text())["records"]
        history = json.loads((PROTOCOLS / "cohort_history.json").read_text())
        previous = set(history["maze_pilot_ids"])
        rows = []
        symbols = {"#": 1, ".": 2, "S": 3, "G": 4, "o": 5}
        for r in records:
            grid = [symbols[x] for x in r["ground_truth"].split()]
            grid = [2 if x == 5 else x for x in grid]
            row = maze_case(r["index"], grid)
            if row:
                row.update(source_index=r["index"], family=row["id"], previous_pilot=row["id"] in previous)
                rows.append(row)
        provenance.update(source_sha256=digest(maze_source), source_records=len(records),
                          labels="Independent BFS distances; any shortest valid path is accepted")
    random.Random(20261208).shuffle(rows)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate source IDs")
    provenance["valid_candidates"] = len(rows)
    write(path, dict(provenance=provenance, cases=rows))
    print("FROZEN_DATA_CREATED", task, len(rows), digest(path), flush=True)
    return path


def pairing(rows, length):
    """Disjoint 2-source blocks (one 3-cycle if odd); no revised outcomes."""
    order = sorted(range(len(rows)), key=lambda i: (length(rows[i]), rows[i]["id"]))
    if len(order) < 2:
        raise ValueError("Need two eligible originals for unrelated controls")
    result, block = {}, 0
    while order:
        size = 3 if len(order) == 3 else 2
        group, order = order[:size], order[size:]
        for j, i in enumerate(group):
            result[i] = (group[(j + 1) % size], block)
        block += 1
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["math", "sudoku", "maze"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maze-source", type=Path)
    parser.add_argument("--sudoku-limit", type=int, default=1600)
    args = parser.parse_args()
    prepare(args.task, args.output, maze_source=args.maze_source, sudoku_limit=args.sudoku_limit)
