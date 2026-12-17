"""GPU workers of stages 3 and 12: one GPU each, sharing the queue of recordings through claims in the output folder,
with retries for transient recorder failures.

    python -m law_refinement.adaptive_stopping.pipeline.sample first       # the first recordings of A
    python -m law_refinement.adaptive_stopping.pipeline.sample originals   # stage 12's recordings of A and B
    python -m law_refinement.adaptive_stopping.pipeline.sample fresh       # the fresh runs of the reset policies
"""
import argparse
import os
from ..config import DATA
from .. import recording_queue as queue, run_recordings as first


def runs_for(stage):
    if stage == 'first':
        return [r for r in first.recordings() if r.chunk.startswith('A')]
    from .recordings import originals, fresh
    return originals() if stage == 'originals' else fresh()


def run(stage):
    from law_refinement.adaptive_stopping import reset_runs_a as shared
    runs = runs_for(stage)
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
