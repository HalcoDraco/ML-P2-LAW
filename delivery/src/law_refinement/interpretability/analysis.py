"""Numerical claim checks only: no report, figures, inference, or model loading."""

from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

from law_refinement.interpretability import DATA_DIR, RESULTS_DIR
SOURCE = DATA_DIR / "revisions"
OUTPUT = RESULTS_DIR / "tables"
OUTPUT.mkdir(exist_ok=True)


def choose(frame, **filters):
    """Select one published statistic, refusing ambiguous or missing rows."""
    for column, value in filters.items():
        frame = frame[frame[column] == value]
    if len(frame) != 1:
        raise ValueError(f"Expected one row for {filters}, found {len(frame)}")
    return frame.iloc[0]


def load(task):
    with (SOURCE / task / "endpoints.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    groups = defaultdict(dict)
    for r in rows:
        for name in ["block", "reading", "correct", "prompt_delta", "same_original_output"]:
            r[name] = int(r[name])
        r["previous_pilot"] = r["previous_pilot"] == "True"
        r["old_answer_retained"] = r["old_answer_retained"] == "True"
        groups[(r["kind"], r["clock"], r["reading"], r["arm"])][r["id"]] = r
    return groups


def summary(values):
    blocks = defaultdict(list)
    for source, block, value in values:
        blocks[block].append(value)
    sums = np.array([sum(v) for v in blocks.values()], float)
    sizes = np.array([len(v) for v in blocks.values()])
    if not len(sums):
        return dict(n=0, effect_pp=None, low_pp=None, high_pp=None, p=None)
    rng = np.random.default_rng(20261208)
    draws = rng.integers(0, len(sums), size=(5000, len(sums)))
    boot = sums[draws].sum(1) / sizes[draws].sum(1)
    low, high = np.quantile(boot, [.025, .975])
    # Exact two-sided block sign-flip test; zeros contribute no random signs.
    weights = Counter(abs(int(x)) for x in sums if x)
    pmf, offset = np.array([1.]), 0
    for weight, count in weights.items():
        q = np.zeros(2 * weight * count + 1)
        q[::2 * weight] = [math.comb(count, k) / (2 ** count) for k in range(count + 1)]
        pmf = np.convolve(pmf, q)
        offset += weight * count
    p = min(1., float(pmf[np.abs(np.arange(len(pmf)) - offset) >= abs(sums.sum())].sum()))
    return dict(n=int(sizes.sum()), blocks=len(blocks), effect_pp=100 * sums.sum() / sizes.sum(),
                low_pp=100 * low, high_pp=100 * high, p=p)


def contrast(a, b, predicate=lambda x, y: True):
    ids = sorted(set(a) & set(b))
    ids = [i for i in ids if predicate(a[i], b[i])]
    values = [(i, a[i]["block"], a[i]["correct"] - b[i]["correct"]) for i in ids]
    result = summary(values)
    if ids:
        result.update(a_correct=sum(a[i]["correct"] for i in ids), b_correct=sum(b[i]["correct"] for i in ids),
                      a_only=sum(a[i]["correct"] and not b[i]["correct"] for i in ids),
                      b_only=sum(b[i]["correct"] and not a[i]["correct"] for i in ids))
    return result


def write_csv(name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUTPUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    all_groups = {t: load(t) for t in ["math", "sudoku", "maze"]}
    contrasts = []
    for task, groups in all_groups.items():
        for kind in sorted({k[0] for k in groups}):
            for budget in [8, 16, 32, 64]:
                for clock in ["restart", "hold"]:
                    a, b = groups[(kind, clock, budget, "reuse")], groups[(kind, clock, budget, "fresh")]
                    contrasts.append(dict(task=task, kind=kind, budget=budget, comparison="reuse_minus_fresh",
                                          clock=clock, **contrast(a, b)))
                a, b = groups[(kind, "restart", budget, "reuse")], groups[(kind, "hold", budget, "reuse")]
                contrasts.append(dict(task=task, kind=kind, budget=budget, comparison="restart_minus_hold_reuse",
                                      clock="paired_clocks", **contrast(a, b)))
    # A conservative family includes every task/edit/budget and both clocks.
    ordered = sorted(range(len(contrasts)), key=lambda i: contrasts[i]["p"])
    adjusted = 0.
    for rank, i in enumerate(ordered):
        adjusted = max(adjusted, min(1., (len(contrasts) - rank) * contrasts[i]["p"]))
        contrasts[i]["holm_p"] = adjusted
    write_csv("contrasts.csv", contrasts)

    clock_edits = []
    for task, local in [("math", "numbers"), ("sudoku", "local_clues"), ("maze", "path_obstruction")]:
        g = all_groups[task]
        for label, kind in [("local", local), ("new_problem", "unrelated")]:
            a, b = g[(kind, "restart", 64, "reuse")], g[(kind, "hold", 64, "reuse")]
            clock_edits.append(dict(task=task, comparison=label, **contrast(a, b)))
        values = []
        for source in g[("unrelated", "restart", 64, "reuse")]:
            def correct(kind, clock):
                return g[(kind, clock, 64, "reuse")][source]["correct"]
            delta = correct("unrelated", "restart") - correct("unrelated", "hold") - correct(local, "restart") + correct(local, "hold")
            values.append((source, g[("unrelated", "restart", 64, "reuse")][source]["block"], delta))
        clock_edits.append(dict(task=task, comparison="new_problem_minus_local_clock_effect", **summary(values)))
    write_csv("clock_edit_dependence.csv", clock_edits)

    groups, checks = all_groups["math"], []
    for kind in ["numbers", "operation", "paraphrase", "unrelated", "unchanged"]:
        a, b = groups[(kind, "restart", 64, "reuse")], groups[(kind, "restart", 64, "fresh")]
        for name, predicate in [
            ("equal_prompt_length", lambda x, y: x["prompt_delta"] == 0),
            ("prompt_delta_at_most_4", lambda x, y: abs(x["prompt_delta"]) <= 4),
            ("both_programs_executable", lambda x, y: x["status"] == y["status"] == "ok"),
            ("new_sources_only", lambda x, y: not x["previous_pilot"]),
        ]:
            checks.append(dict(kind=kind, subset=name, **contrast(a, b, predicate)))
        failures = [i for i in a if b[i]["correct"] and not a[i]["correct"]]
        checks.append(dict(kind=kind, subset="fresh_succeeds_reuse_fails", n=len(failures),
            valid_but_wrong=sum(a[i]["status"] == "ok" for i in failures),
            invalid_or_ungradable=sum(a[i]["status"] != "ok" for i in failures),
            repeats_original_numeric_answer=sum(a[i]["old_answer_retained"] for i in failures),
            repeats_original_code=sum(a[i]["same_original_output"] for i in failures)))
    a = groups[("numbers", "restart", 8, "reuse")]
    b = groups[("numbers", "restart", 64, "fresh")]
    checks.append(dict(kind="numbers", subset="reuse8_minus_fresh64", **contrast(a, b)))
    a, b = groups[("paraphrase", "restart", 64, "reuse")], groups[("unchanged", "restart", 64, "reuse")]
    checks.append(dict(kind="paraphrase", subset="edited_minus_unchanged_reuse", **contrast(a, b)))
    warm_p, cold_p = groups[("paraphrase", "restart", 64, "reuse")], groups[("paraphrase", "restart", 64, "fresh")]
    warm_s, cold_s = groups[("unchanged", "restart", 64, "reuse")], groups[("unchanged", "restart", 64, "fresh")]
    values = [(i, warm_p[i]["block"], warm_p[i]["correct"] - cold_p[i]["correct"]
               - warm_s[i]["correct"] + cold_s[i]["correct"]) for i in warm_p]
    checks.append(dict(kind="paraphrase", subset="edit_by_initial_state_interaction", **summary(values)))
    write_csv("robustness.csv", checks)

    failures, length_bins = [], []
    for kind in ["numbers", "operation", "paraphrase", "unrelated", "unchanged"]:
        for clock in ["restart", "hold"]:
            for arm in ["reuse", "fresh"]:
                rows = list(groups[(kind, clock, 64, arm)].values())
                failures.append(dict(kind=kind, clock=clock, arm=arm, n=len(rows),
                    correct=sum(r["correct"] for r in rows),
                    executable=sum(r["status"] == "ok" for r in rows),
                    wrong_numeric=sum(r["status"] == "ok" and not r["correct"] for r in rows),
                    invalid_or_ungradable=sum(r["status"] != "ok" for r in rows),
                    wrong_repeats_original_number=sum(r["old_answer_retained"] and not r["correct"] for r in rows),
                    same_original_code=sum(r["same_original_output"] for r in rows)))
        a, b = groups[(kind, "restart", 64, "reuse")], groups[(kind, "restart", 64, "fresh")]
        for low, high in [(0, 0), (1, 4), (5, 15), (16, 1000)]:
            length_bins.append(dict(kind=kind, abs_delta_low=low, abs_delta_high=high,
                **contrast(a, b, lambda x, y: low <= abs(x["prompt_delta"]) <= high)))
    write_csv("failure_types.csv", failures)
    write_csv("length_bins.csv", length_bins)

    audit = {}
    for task, groups in all_groups.items():
        cohort = json.loads((SOURCE / task / "summary.json").read_text())["cohort"]
        inputs = json.loads((DATA_DIR / "inputs" / (task + ".json")).read_text())["cases"]
        cases = [dict(source=r, variants=r.get("variants", []),
                      block=groups[("unrelated", "restart", 64, "reuse")][r["id"]]["block"])
                 for r in inputs]
        assert len(cases) == len({r["source"]["id"] for r in cases}) == 500
        assert all(len(values) == 500 for values in groups.values()), "Truncation or missing endpoints"
        for c in cases:
            if task == "math":
                para = next(v for v in c["variants"] if v["kind"] == "paraphrase")
                assert para["gold"] == c["source"]["gold"]
        exit = json.loads((SOURCE / task / "completion.json").read_text())
        assert exit["exit_code"] == 0
        audit[task] = dict(selected=500, screened=cohort["screened"],
            new_source_count=sum(not r["source"].get("previous_pilot", False) for r in cases),
            elapsed_minutes=(exit["finished"] - exit["started"]) / 60,
            group_sizes=dict(Counter(Counter(c["block"] for c in cases).values())))
    audit.update(test_family=len(contrasts),
                 uncertainty="5000 block-bootstrap replicates; exact paired block sign-flip p; Holm over full 156-contrast task/edit/clock/budget grid. Exploratory analysis.")
    (OUTPUT / "checks.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))
    print("PRIMARY ROBUSTNESS")
    for r in checks:
        if r["subset"] in ["equal_prompt_length", "prompt_delta_at_most_4", "fresh_succeeds_reuse_fails", "reuse8_minus_fresh64", "edit_by_initial_state_interaction"]:
            print(r)
    print("SELECTED CONTRASTS")
    for r in contrasts:
        if r["task"] == "math" and r["budget"] in [8, 64] and r["clock"] in ["restart", "paired_clocks"]:
            print(r)


if __name__ == "__main__":
    main()
