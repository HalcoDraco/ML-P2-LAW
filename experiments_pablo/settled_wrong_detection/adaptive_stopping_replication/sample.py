"""A100 workers. Shared queue on the study filesystem, with retries for transient recorder failures."""
import argparse
import os
from .setup_study import DATA, first, queue


def runs_for(stage):
    if stage == 'first':
        return [r for r in first.recordings() if r.chunk.startswith('A')]
    from .replication import originals, fresh
    return originals() if stage == 'originals' else fresh()


def run(stage):
    from experiments_pablo.settled_wrong_detection.lib import reset_runs_a as shared
    runs = runs_for(stage)
    assert os.environ['SLURM_JOB_PARTITION'] in ('a100', 'a100-fast')
    assert len(queue.visible_gpus()) == 1
    # Claims and logs are relative to the common data root, even for arrays
    # which combine A's first replica and the remaining frontier recordings.
    status = shared.run_shared(runs, queue.visible_gpus(), 3, 7, 10, data=DATA,
                               claims=DATA / 'claims' / stage, retries=2)
    return status


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['first', 'originals', 'fresh'])
    args = parser.parse_args()
    raise SystemExit(run(args.stage))
