"""Summarize when recorded LAW argmax decodes stop changing correctness."""

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import HTML, Markdown, display

from scripts.stopping_rules import settle_pass


STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
TASKS = {
    "sudoku": ("Sudoku-Hard", "sudoku-hard", 1.0),
    "maze": ("Maze-Hard", "maze-hard", 1.0),
    "gsm8k": ("GSM8K", "gsm8k-ft50k", 0.1),
}
PERCENTAGES = (90, 95, 98, 99, 100)


def recording_paths():
    team = STUDY / "adaptive_stopping_replication"
    no_injection = STUDY / "adaptive_stopping_replication_without_injection"
    for study in (STUDY, team, no_injection):
        model = "sudoku-persistent-8-without-injection" if study == no_injection else "*"
        for folder in ("recordings", "p2/recordings"):
            for path in sorted((study / "data" / folder).glob(f"{model}/*/meta.json")):
                yield "Main", path
    for path in sorted((ROOT / "raw_data").glob("*/*/meta.json")):
        if re.search(r"(?:^|[-_])(?:pilot|smoke(?:[-_]?test)?)(?:[-_]|$)", path.parent.name, re.IGNORECASE):
            continue
        if path.with_name("metrics.npz").is_file():
            yield "Archive", path


@dataclass(frozen=True)
class Recording:
    path: Path
    meta: dict
    problem_ids: tuple
    t: np.ndarray
    correct: np.ndarray


def read_recording(path, meta, task):
    size, steps = meta["num_problems"], meta["steps"]
    id_key = "gsm8k_test_indices" if task == "gsm8k" else "dataset_indices"
    with np.load(path.with_name("metrics.npz"), allow_pickle=False) as data:
        problem_ids = meta.get(id_key) or meta.get("problem_ids") or data["problem"].tolist()
        t = data["t"].astype(np.float64, copy=False)
        correct = data["correct_argmax"]
    if len(problem_ids) != size or size < 1 or steps < 1:
        raise ValueError(f"Invalid problem or pass count in {path}")
    if correct.shape != (size, steps) or not np.isin(correct, (0, 1)).all():
        raise ValueError(f"Expected one binary argmax correctness score per problem and pass in {path}")
    if t.shape != (steps,) or not np.all((0 <= t) & (t <= 1)):
        raise ValueError(f"Expected a recorded time in [0, 1] for every pass in {path}")
    return Recording(path, meta, tuple(problem_ids), t, correct.astype(bool))


def sampling_signature(recording):
    meta = recording.meta
    return (meta.get("checkpoint_source") or meta.get("checkpoint"), meta.get("dataset"),
            meta.get("versions", {}).get("gpu"), meta.get("ema"),
            meta.get("state_update", "law"), meta.get("init", "tokens"), meta.get("time", "lab"))


def pool_recordings(recordings):
    """Combine shards with identical sampling settings and disjoint problems."""
    first = recordings[0]
    seen_ids = set()
    for recording in recordings:
        if sampling_signature(recording) != sampling_signature(first) or not np.array_equal(recording.t, first.t):
            raise ValueError(f"Incompatible recordings {first.path} and {recording.path}")
        ids = recording.problem_ids
        if len(set(ids)) != len(ids) or seen_ids.intersection(ids):
            raise ValueError(f"Repeated problem IDs in {recording.path}")
        seen_ids.update(ids)
    return np.concatenate([recording.correct for recording in recordings], axis=0)


def setup():
    """Read the stored time and correctness arrays and compute empirical settling thresholds."""
    groups = defaultdict(list)
    for cohort, path in recording_paths():
        meta = json.loads(path.read_text())
        model = meta.get("model") or path.parent.parent.name
        task = meta.get("task") or model.split("-")[0]
        if task not in TASKS or meta.get("replicas", 1) > 1:
            continue
        tag = path.parent.name if cohort == "Archive" else ""
        key = (cohort, task, model, meta["steps"], float(meta["temperature"]), tag)
        groups[key].append(read_recording(path, meta, task))
    if not groups:
        raise FileNotFoundError("No trajectory recordings found in this checkout.")

    rows = []
    for (cohort, task, model, steps, temperature, tag), recordings in sorted(groups.items()):
        first = recordings[0]
        correct = pool_recordings(recordings)
        size = correct.shape[0]
        # Zero-based ranks of the smallest passes that cover at least each requested share.
        ranks = (size * np.asarray(PERCENTAGES) + 99) // 100 - 1
        passes = np.sort(settle_pass(correct))[ranks]
        row = {"task": task, "Checkpoint": model, "N": steps, "T": temperature, "Cohort": cohort,
               "Problems": size, "Final accuracy": correct[:, -1].mean(),
               "Schedule": first.meta.get("time", "lab"), "Recording": tag,
               "GPU": first.meta.get("versions", {}).get("gpu", "—")}
        row.update(zip(_metric_columns("steps"), passes))
        row.update(zip(_metric_columns("progress"), 1.0 - first.t[passes - 1]))
        rows.append(row)
    return pd.DataFrame(rows)


def _task_rows(results, task, *, other_temperatures=False):
    _, released_checkpoint, reference_temperature = TASKS[task]
    rows = results.loc[(results["task"] == task) & (results["Cohort"] == "Main")]
    at_reference = rows["T"].eq(reference_temperature)
    rows = rows.loc[~at_reference if other_temperatures else at_reference]
    return rows.assign(Replication=rows["Checkpoint"].ne(released_checkpoint))


def show_average(results, metric):
    rows = pd.concat([
        _task_rows(results, task).sort_values(["Replication", "Checkpoint", "N"]).assign(Task=task_name)
        for task, (task_name, _, _) in TASKS.items()
    ])
    grouped = rows.groupby(["Task", "Checkpoint", "T"], sort=False)
    averages = grouped[_metric_columns(metric)].mean()
    averages["N values"] = grouped["N"].agg(lambda values: ", ".join(map(str, values)))
    _display_table(averages.reset_index(), ["Task", "Checkpoint", "T", "N values"], metric, averaged=True)


def show_task(results, task, metric, *, other_temperatures=False):
    rows = _task_rows(results, task, other_temperatures=other_temperatures)
    if rows.empty:
        display(Markdown(f"No matching sciCORE recordings for {TASKS[task][0]}."))
        return
    rows = rows.sort_values(["N", "T", "Replication", "Checkpoint"])
    budget_columns = ["N", "T"] if other_temperatures else ["N"]
    _display_table(rows, budget_columns + ["Checkpoint", "Problems", "Final accuracy"], metric)


def show_archive(results, metric):
    rows = results.loc[results["Cohort"] == "Archive"]
    if rows.empty:
        return
    names = {task: name for task, (name, _, _) in TASKS.items()}
    rows = rows.assign(Task=rows["task"].map(names)).sort_values(["Task", "N", "T", "Checkpoint", "Recording"])
    display(Markdown(f"### {metric.capitalize()} in other trajectory recordings\n\n"
                     "Each row uses an individual recording from `raw_data/`."))
    _display_table(rows, ["Task", "N", "T", "Checkpoint", "Problems", "Final accuracy",
                          "Schedule", "GPU", "Recording"], metric)


def _metric_columns(metric):
    return [f"{metric}_{percent}" for percent in PERCENTAGES]


def _display_table(rows, columns, metric, *, averaged=False):
    percent_columns = _metric_columns(metric)
    labels = {column: f"{percent}%" for column, percent in zip(percent_columns, PERCENTAGES)}
    table = rows.loc[:, columns + percent_columns].rename(columns=labels)
    formats = {"Final accuracy": "{:.1%}".format, "T": "{:g}".format}
    if metric == "progress":
        formats.update(dict.fromkeys(labels.values(), "{:.6f}".format))
    elif averaged:
        formats.update(dict.fromkeys(labels.values(), "{:.2f}".format))
    display(HTML(table.to_html(index=False, border=0, justify="left", formatters=formats)))
