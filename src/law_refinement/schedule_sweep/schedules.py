"""The time-conditioning and temperature schedules of the sweep.

Pure Python, no torch: the values the sampler uses at each of the N passes. A setting is one time schedule
and one temperature schedule; the lab's sampler is `Setting("lab", "const1")`.

Time schedules, for pass j = 0..N-1 and u_j = j/(N-1):
    lab           the lab's grid: the first N entries of linspace(1, 1e-5, N+1) (`time_values` returns None)
    const1/const0 t_j = 1 or 0 at every pass
    linear        t_j = 1 - u_j (ends at 0)
    linear-to-e   t_j = 1 - (1 - e) u_j (ends at e)
    log           t_j = 1 - log(1 + 9 u_j) / log(10)
    cosine        t_j = (1 + cos(pi u_j)) / 2
Temperature schedules, with r = 1 - u_j the fraction of passes left:
    const<A>      T = A at every pass (const0: the argmax limit, see `pilot.sample`)
    linear<A>     T = A r, annealed linearly from A to 0 on the last pass
"""
from dataclasses import dataclass
import json
import math

TEMPERATURES = ("const2", "const1", "const0", "linear4", "linear3", "linear2", "linear1")


@dataclass(frozen=True)
class Setting:
    time: str
    temperature: str


BASELINE = Setting("lab", "const1")

# The appendix heatmap's rows, columns and panels, in order.
FIGURE_TIMES = {"lab": "Lab", "linear": "Linear", "log": "Log", "const1": "$t=1$", "const0": "$t=0$"}
FIGURE_TEMPERATURES = {"const2": "2", "const1": "1", "const0": "0", "linear4": "4→0",
                       "linear3": "3→0", "linear2": "2→0", "linear1": "1→0"}
FIGURE_TASKS = {"sudoku-hard": "Sudoku-Hard", "maze-hard": "Maze-Hard", "gsm8k-ft50k": "GSM8K"}


def time_values(spec, steps):
    if spec == "lab":
        return None
    progress = [i / (steps - 1) for i in range(steps)]
    if spec == "const1":
        return [1.0] * steps
    if spec == "const0":
        return [0.0] * steps
    if spec == "linear":
        return [1 - u for u in progress]
    if spec.startswith("linear-to-"):
        end = float(spec.removeprefix("linear-to-"))
        if not 0 <= end <= 1:
            raise ValueError(f"Linear endpoint outside [0, 1]: {end}")
        return [(1 - u) + end * u for u in progress]
    if spec == "log":
        return [1 - math.log1p(9 * u) / math.log1p(9) for u in progress]
    if spec == "cosine":
        return [(1 + math.cos(math.pi * u)) / 2 for u in progress]
    raise ValueError(spec)


def temperature_at(spec, remaining):
    if spec.startswith("linear"):
        return int(spec.removeprefix("linear")) * remaining
    return float(spec.removeprefix("const"))


def temperature_values(spec, steps):
    """The temperature at each pass, as the sweeps write it to their metadata."""
    return [temperature_at(spec, 1 - i / (steps - 1)) for i in range(steps)]


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)
