"""Freeze geometry inputs, including source revisions and grouping IDs."""
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import random
import re
import sys
from law_refinement.interpretability import native as mac
from law_refinement.interpretability import PROTOCOLS
from law_refinement.interpretability.runtime import atomic_json, fingerprint

def make_sudoku(index_seed):
    index, seed = index_seed
    from law_refinement.interpretability.variants import sudoku_solutions, sudoku_tokens
    sys.path.insert(0, str(mac.LAB))
    from sudoku_generator import _fill_grid
    rng = random.Random(seed)
    board = [[0] * 9 for _ in range(9)]
    if not _fill_grid(board, rng):
        raise RuntimeError("Sudoku generation failed")
    target = [v for line in board for v in line]
    puzzle = target.copy()
    order = list(range(81))
    rng.shuffle(order)
    clues = 81
    for position in order:
        if clues == 30:
            break
        old, puzzle[position] = puzzle[position], 0
        try:
            unique = sudoku_solutions(puzzle)[0] == 1
        except ValueError:
            unique = False
        if unique:
            clues -= 1
        else:
            puzzle[position] = old
    count, solution = sudoku_solutions(puzzle)
    if count != 1 or solution != target:
        raise RuntimeError("Independent Sudoku uniqueness check failed")
    return dict(id=f"sudoku_{seed}", source_index=index, generation_seed=seed,
                grid=sudoku_tokens(puzzle), target=sudoku_tokens(target), clues=clues)


def prepare_cases(task, count, output, seed, workers, maze_source):
    """Freeze and hash the entire input cohort before measuring any predictions."""
    path = output / "cases.jsonl"
    if path.exists():
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if len(rows) != count:
            raise ValueError("Frozen cohort size differs from requested size")
        expected=json.loads((output/"dataset.json").read_text())["sha256"]
        if fingerprint(path) != expected:
            raise RuntimeError("Frozen dataset checksum mismatch")
        return rows
    rows, seen = [], set()
    provenance = dict(task=task.task, seed=seed, selection="inputs only; no model outcomes")
    if task.task == "math":
        from datasets import load_dataset
        historical = json.loads((PROTOCOLS / "geometry_math_dataset.json").read_text())
        revision = os.environ.get("LAW_TINYGSM_REVISION") or historical["revision"]
        provenance.update(dataset="TinyGSM/TinyGSM", revision=revision,
                          reference_warning="Executable synthetic references may be semantically incorrect")
        stream = load_dataset("TinyGSM/TinyGSM", split="train", revision=revision,
                              streaming=True).shuffle(seed=seed, buffer_size=2048)
        rejected = 0
        for index, source in enumerate(stream):
            row = dict(id=f"tinygsm_{index}", source_index=index,
                       question=source.get("question", "").strip(),
                       reference=source.get("code", "").strip())
            normalized=re.sub(r"\d+(?:[.,]\d+)*","#",row["question"].lower())
            row["numeric_template_group"]=hashlib.sha256(" ".join(normalized.split()).encode()).hexdigest()
            key = row["question"]
            # A fixed generated window is required for position-matched comparisons.
            if not key or key in seen or len(task.prompt(row)) > task.length - 32:
                rejected += 1
                continue
            rows.append(row)
            seen.add(key)
            if len(rows) == count:
                break
        provenance["rejected_inputs"] = rejected
    elif task.task == "sudoku":
        provenance.update(generator="lab fill order + independent MRV uniqueness",
                          requested_clues=30, retains_higher_clue_count_when_removal_exhausted=True)
        import multiprocessing
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for start in range(0, count, 64):
                jobs = [(i, seed + i) for i in range(start, min(start + 64, count))]
                for row in pool.map(make_sudoku, jobs, chunksize=2):
                    key = tuple(row["grid"])
                    if key in seen:
                        raise RuntimeError("Duplicate Sudoku input")
                    seen.add(key)
                    rows.append(row)
                print(json.dumps(dict(event="prepared", task="sudoku", count=len(rows))), flush=True)
    else:
        from law_refinement.interpretability.variants import maze_solution
        provenance.update(dataset="laboratory Maze-Hard validation", source_sha256=fingerprint(maze_source))
        original = json.loads(Path(maze_source).read_text())["records"]
        random.Random(seed).shuffle(original)
        symbols = {"#": 1, ".": 2, "S": 3, "G": 4, "o": 5}
        for record in original:
            grid = [symbols[x] for x in record["ground_truth"].split()]
            grid = [2 if x == 5 else x for x in grid]
            target, distance = maze_solution(grid)
            if target is None or tuple(grid) in seen:
                raise RuntimeError("Maze cohort contains an unreachable or duplicate input")
            rows.append(dict(id=f"maze_{record['index']}", source_index=record["index"],
                             grid=grid, target=target, distance=distance))
            seen.add(tuple(grid))
            if len(rows) == count:
                break
    if len(rows) != count:
        raise RuntimeError(f"Requested {count} independent inputs, found {len(rows)}")
    temporary = path.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    provenance.update(count=len(rows), sha256=fingerprint(temporary))
    atomic_json(output / "dataset.json", provenance)
    temporary.replace(path)
    return rows
