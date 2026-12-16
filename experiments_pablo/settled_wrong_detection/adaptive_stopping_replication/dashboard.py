"""Index this study's complete trajectories in an isolated copy of the static dashboard."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from .setup_study import DATA, first
from .replication import originals, fresh

ROOT = first.ROOT
sys.path.insert(0, str(ROOT / 'scripts'))
import build_dashboard as bd

RAW = DATA / 'dashboard_recordings'
OUT = DATA / 'dashboard' / 'data'
OPTIONS = SimpleNamespace(topk=8, offline=True)


def build(rel):
    bd.Vocab.offline = True
    entry = OUT / bd.experiment_id(rel) / 'entry.json'
    if entry.exists() and json.loads(entry.read_text())['stamp'] == bd.input_stamp(RAW / rel, OPTIONS):
        return
    bd.build_experiment(RAW / rel, rel, OUT, OPTIONS)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for asset in (ROOT / 'dashboard').iterdir():
        if asset.suffix in ('.html', '.js', '.css'):
            shutil.copyfile(asset, OUT.parent / asset.name)
    paths = []
    for run in originals() + fresh():
        rel = Path(run.spec['model']) / run.name
        link = RAW / rel
        link.parent.mkdir(parents=True, exist_ok=True)
        target = Path(os.path.relpath(run.first, link.parent))
        assert (run.first / 'metrics.npz').is_file()
        if link.is_symlink() and link.readlink() != target:
            link.unlink()
        if not link.is_symlink():
            link.symlink_to(target, target_is_directory=True)
        assert link.resolve() == run.first
        paths.append(rel)
    assert len(set(map(bd.experiment_id, paths))) == len(paths) == 1176
    with ProcessPoolExecutor(max_workers=int(os.environ['SLURM_CPUS_PER_TASK']),
                             mp_context=multiprocessing.get_context('fork')) as pool:
        list(pool.map(build, paths))
    # Reuse the entries to produce the normal standalone index. The builder owns
    # only this study's output, so older experiments cannot be pruned.
    subprocess.run([sys.executable, 'scripts/build_dashboard.py', '--raw-dir', str(RAW), '--out-dir', str(OUT),
                    '--only', '__index_only__', '--offline'], cwd=ROOT, check=True)
    assert (OUT / 'index.js').stat().st_size > 0
    assert len(list(OUT.glob('*/entry.json'))) == len(paths)


if __name__ == '__main__':
    main()
