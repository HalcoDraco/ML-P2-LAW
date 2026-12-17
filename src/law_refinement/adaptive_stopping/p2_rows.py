"""Part 2's rows: every run's pass grid in A or B, with part 2's 42 signals, Route A's nine vectors, Route B's
features, the labels of the four heads, run weights and, on A, the problem folds. Paths are in the output folder
(config.DATA, written <output> here).

Sources: a replay (mode 'third') reads its trajectory from the first recording it repeats (<output>/recordings/) and
its routes from the replay (<output>/p2/replays/); the other recordings (mode 'first_v2', among them the new chunks
of Sudoku and Maze, A1-A3 and B1-B3) read everything from their own folder (<output>/p2/recordings/). Route B's
versions are 'plus_<loss>', with the per-slot loss chosen at stage 11 (B-s dropped there).

Heads: W (wrong now), F (ends wrong), F_given_W (ends wrong, fitted and scored on the rows with W = 1 only) and
cases (0 right now, 1 wrong now and ends wrong, 2 wrong now and ends right). Each run has total weight one over its
grid passes, as in part 1; F_given_W keeps those weights on its rows.

Folds (<output>/p2/folds.json): part 1's problems keep their folds (<output>/route_b_models/folds.json); the new
problems of A get 5 folds from StratifiedKFold (shuffled, seed 0, part 1's) on those problems together, in chunk
order, stratified by F at the base setting. A problem keeps its fold in every setting.
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .features import CLOCK_NAMES, pass_grid, read_rows_v2
from .hidden_states import P2_ROUTE_B_VERSIONS, ROUTE_A_NAMES_V2, ROUTE_B_MODELS, ROUTE_B_NAMES_V2
from .p2_recordings import P2, chosen_loss, recordings_p2
from .run_recordings import DATA, queue


FOLDS = P2 / 'folds.json'
PART1_FOLDS = DATA / 'route_b_models' / 'folds.json'
FOLD_SEED = 0
N_FOLDS = len(ROUTE_B_MODELS) - 1
BINARY_HEADS = ('W', 'F', 'F_given_W')
HEADS = BINARY_HEADS + ('cases',)
CASES = ('right_now', 'wrong_ends_wrong', 'wrong_ends_right')
INDEX = ('recording', 'problem_id', 'pass_s', 'N', 'T')


def split_of(chunk):
    """'A', 'B' or 'C' ('C' is chunk B4, the original study's extra GSM8K test, absent from the delivered splits)."""
    return 'C' if chunk == 'B4' else chunk[0]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temporary = Path(folder) / path.name
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
        temporary.replace(path)


@dataclass
class Source:
    """One recording of part 2's rows."""
    task: str
    chunk: str
    N: int
    T: float
    ids: list
    name: str
    trajectory: Path      # metrics.npz, step0.npz and meta.json
    routes: Path          # route_a.npz and route_b.npz of part 2
    part1_route_b: Path   # part 1's Route B features: stage 5's route_b.npz, or the new recording's route_b_part1.npz
    new: bool             # a new chunk of part 2


def sources(task, split, loss=None):
    out = []
    for r in recordings_p2((loss or chosen_loss() or 'focal',)):
        if r.task != task or split_of(r.chunk) != split:
            continue
        if r.mode == 'third':
            part1_b = DATA / 'repeats' / r.spec['model'] / r.name / 'route_b.npz'
            out.append(Source(r.task, r.chunk, r.N, r.T, r.ids, r.name, r.first, r.out, part1_b, False))
        else:
            out.append(Source(r.task, r.chunk, r.N, r.T, r.ids, r.name, r.out, r.out, r.out / 'route_b_part1.npz', True))
    return out


def base_setting(task):
    spec = queue.TASKS[task]
    return spec['N'], spec['T']


def fold_manifest(write=True):
    """<output>/p2/folds.json, made on first use: part 1's folds unchanged and the new problems' folds."""
    part1 = json.loads(PART1_FOLDS.read_text())
    if FOLDS.is_file():
        saved = json.loads(FOLDS.read_text())
        for task, entry in part1.items():
            if (saved[task]['part1'] != dict(problem_ids=entry['problem_ids'], fold=entry['fold'])
                    or saved[task]['problem_ids'][:len(entry['problem_ids'])] != entry['problem_ids']
                    or saved[task]['fold'][:len(entry['fold'])] != entry['fold']):
                raise ValueError(f"{FOLDS}: {task}: part 1's fold assignments changed")
        return saved
    manifest = {}
    for task, entry in part1.items():
        N, T = base_setting(task)
        if entry['base'] != {'N': N, 'T': T}:
            raise ValueError(f'{PART1_FOLDS}: {task}: unexpected base setting')
        new_ids, new_wrong = [], []
        for source in sources(task, 'A'):
            if source.new and (source.N, source.T) == (N, T):
                with np.load(source.trajectory / 'metrics.npz', allow_pickle=False) as metrics:
                    new_wrong.extend(~metrics['correct_argmax'][:, -1].astype(bool))
                new_ids.extend(source.ids)
        new_folds = []
        if new_ids:
            if len(set(new_ids)) != len(new_ids) or set(new_ids) & set(entry['problem_ids']):
                raise ValueError(f'{task}: the new problems of A repeat a problem')
            new_folds = np.empty(len(new_ids), dtype=int)
            splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=FOLD_SEED)
            for fold, (_, held_out) in enumerate(splitter.split(np.asarray(new_ids), np.asarray(new_wrong))):
                new_folds[held_out] = fold
            new_folds = new_folds.tolist()
        manifest[task] = dict(base=entry['base'], seed=FOLD_SEED,
                              problem_ids=entry['problem_ids'] + new_ids, fold=entry['fold'] + new_folds,
                              part1=dict(problem_ids=entry['problem_ids'], fold=entry['fold']),
                              new=dict(problem_ids=new_ids, fold=new_folds,
                                       wrong_at_base=[bool(v) for v in new_wrong]))
    if write:
        write_json(FOLDS, manifest)
    return manifest


@dataclass
class Rows2:
    """Part 2's rows of one task and split, in source order, then problem, then grid pass."""
    signals: np.ndarray
    signal_names: tuple
    W: np.ndarray
    F: np.ndarray
    weight: np.ndarray
    fold: np.ndarray
    index: dict
    recordings: list
    base_F: dict
    route_a: np.ndarray = None
    route_b: dict = None
    run: np.ndarray = None
    runs: list = field(default_factory=list)  # (start, stop) of each run's rows

    @property
    def clock(self):
        return self.signals[:, -len(CLOCK_NAMES):]

    def __len__(self):
        return len(self.W)

    def labels(self, head):
        """The head's label of every row (cases: 0, 1, 2)."""
        if head == 'W':
            return self.W
        if head in ('F', 'F_given_W'):
            return self.F
        if head == 'cases':
            return np.where(~self.W, 0, np.where(self.F, 1, 2))
        raise ValueError(head)

    def mask(self, head):
        """The rows a head is fitted and scored on."""
        return self.W if head == 'F_given_W' else np.ones(len(self), dtype=bool)

    def partitions(self):
        return [(np.flatnonzero(self.fold != f), np.flatnonzero(self.fold == f)) for f in range(N_FOLDS)]


def load_rows(task, split, loss=None, route_a=True, route_b=True, folds=None, srcs=None):
    """Read every source of a task and split. Route A's vectors take 4.4 GB on Sudoku's A.

    srcs: other recordings to read instead of the split's (Source objects, e.g. the reset experiments' fresh runs)."""
    loss = loss or chosen_loss()
    if route_b and loss is None:
        raise ValueError('Route B needs the per-slot loss chosen at stage 11')
    versions = tuple(f'{version}_{loss}' for version in P2_ROUTE_B_VERSIONS)
    srcs = sources(task, split, loss) if srcs is None else srcs
    if not srcs:
        raise ValueError(f'{task} has no recordings in {split}')
    assignment = None
    if split == 'A':
        manifest = (folds or fold_manifest())[task]
        assignment = dict(zip(manifest['problem_ids'], manifest['fold'], strict=True))
    sizes = [len(s.ids) * len(pass_grid(s.N)) for s in srcs]
    n = sum(sizes)
    signals = W = F = None
    vectors = route_b_vectors = None
    weight = np.empty(n)
    fold = np.full(n, -1)
    index = {key: np.empty(n, dtype=np.int64 if key != 'T' else np.float64) for key in INDEX}
    run = np.empty(n, dtype=np.int64)
    runs, base_F, names = [], {}, None
    start = 0
    for i, (source, size) in enumerate(zip(srcs, sizes)):
        rows = read_rows_v2(source.trajectory)
        passes = pass_grid(source.N)
        shape = (len(source.ids), len(passes))
        if (rows['ids'].tolist() != source.ids or not np.array_equal(rows['passes'], passes)
                or rows['N'] != source.N or rows['T'] != source.T or rows['X'].shape[:2] != shape
                or not np.isfinite(rows['X']).all()):
            raise ValueError(f'{source.trajectory}: rows differ from the queue')
        if names is None:
            names = tuple(rows['names'])
            signals = np.empty((n, len(names)), dtype=np.float32)
            W, F = np.empty(n, dtype=bool), np.empty(n, dtype=bool)
        elif tuple(rows['names']) != names:
            raise ValueError(f'{source.trajectory}: other signal names')
        stop = start + size
        signals[start:stop] = rows['X'].reshape(size, -1)
        W[start:stop] = rows['W'].ravel()
        F[start:stop] = np.repeat(rows['F'], len(passes))
        weight[start:stop] = rows['weights'].ravel()
        index['recording'][start:stop] = i
        index['problem_id'][start:stop] = np.repeat(source.ids, len(passes))
        index['pass_s'][start:stop] = np.tile(passes, len(source.ids))
        index['N'][start:stop] = source.N
        index['T'][start:stop] = source.T
        for p in range(len(source.ids)):
            run[start + p * len(passes):start + (p + 1) * len(passes)] = len(runs)
            runs.append((start + p * len(passes), start + (p + 1) * len(passes)))
        if assignment is not None:
            fold[start:stop] = np.repeat([assignment[p] for p in source.ids], len(passes))
        if (source.N, source.T) == base_setting(task):
            base_F.update(zip(source.ids, map(bool, rows['F'])))
        if route_a:
            with np.load(source.routes / 'route_a.npz', allow_pickle=False) as data:
                a = data['vectors']
                if (tuple(data['names']) != ROUTE_A_NAMES_V2 or not np.array_equal(data['passes'], passes)
                        or a.shape[:3] != (*shape, len(ROUTE_A_NAMES_V2)) or a.dtype != np.float32):
                    raise ValueError(f'{source.routes}: invalid Route A vectors')
                if vectors is None:
                    vectors = np.empty((n, len(ROUTE_A_NAMES_V2), a.shape[-1]), dtype=np.float32)
                vectors[start:stop] = a.reshape(size, *a.shape[2:])
            if not np.isfinite(vectors[start:stop]).all():
                raise ValueError(f'{source.routes}: nonfinite Route A vectors')
        if route_b:
            with np.load(source.routes / 'route_b.npz', allow_pickle=False) as data:
                b = data['vectors']
                saved = tuple(data['versions'].tolist())
                if (not set(versions) <= set(saved) or tuple(data['models']) != ROUTE_B_MODELS
                        or tuple(data['names']) != ROUTE_B_NAMES_V2 or not np.array_equal(data['passes'], passes)
                        or b.shape != (*shape, len(saved), len(ROUTE_B_MODELS), len(ROUTE_B_NAMES_V2))
                        or not np.isfinite(b).all()):
                    raise ValueError(f'{source.routes}: invalid Route B features')
                if route_b_vectors is None:
                    route_b_vectors = {v: np.empty((n, len(ROUTE_B_MODELS), len(ROUTE_B_NAMES_V2)), dtype=np.float32)
                                       for v in versions}
                for v in versions:
                    route_b_vectors[v][start:stop] = b[:, :, saved.index(v)].reshape(size, *b.shape[3:])
        start = stop
    if names[-len(CLOCK_NAMES):] != CLOCK_NAMES:
        raise ValueError('the clock must be the last signal columns')
    if assignment is not None and (fold < 0).any():
        raise ValueError(f'{task}: a problem of A has no fold')
    rows = Rows2(signals, names, W, F, weight, fold, index, [s.name for s in srcs], base_F, vectors,
                 None if route_b_vectors is None else {v.rsplit('_', 1)[0]: x for v, x in route_b_vectors.items()},
                 run, runs)
    return rows


def route_b_features(rows, version, model):
    """Route B's 12 features of one version from one per-slot model: 'fold<k>' or 'all', or 'own' for each row's
    own fold model (each problem of A takes the model of its fold, which never saw it)."""
    values = rows.route_b[version]
    if model == 'own':
        return values[np.arange(len(rows)), rows.fold]
    return values[:, ROUTE_B_MODELS.index(model)]


def inputs_digest(task, split, loss=None):
    """A digest of the inputs of a task and split: every source's meta.json and route files' sizes."""
    digest = hashlib.sha256()
    for source in sources(task, split, loss):
        for path in (source.trajectory / 'meta.json', source.routes / 'meta.json'):
            digest.update(path.read_bytes() if path.is_file() else b'-')
    return digest.hexdigest()
