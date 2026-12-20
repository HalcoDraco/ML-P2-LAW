"""Show the replication's allocations and actual spend. Only the final batch job writes the ledger."""
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
MANIFEST = DATA / 'jobs.jsonl'
PABLO = HERE.parents[1]
# Pablo's recorded total before this run: CHF 9.739 after the first replication (notebook 2026-12-15 05:06),
# plus the pass-curriculum study's estimated CHF 12.49 and job 36920064's CHF 0.039 (notebook 2026-12-15 and 16).
PRIOR_CHF = 22.268
SUPPORT = {'tests', 'tests-final', 'ledger'}


def accounting():
    jobs = {j['id']: j['name'] for j in map(json.loads, MANIFEST.read_text().splitlines())}
    fields = 'JobID%40,Partition,QOS,State%40,ElapsedRaw,AllocCPUS,AllocTRES%160,ExitCode,NodeList%160'
    raw = subprocess.check_output(['sacct', '-X', '-nP', '-j', ','.join(jobs), '--format=' + fields], text=True)
    states = defaultdict(Counter)
    rows = []
    for line in raw.splitlines():
        jid, part, qos, state, seconds, cores, tres, exitcode, nodes = line.split('|')
        key = jid.split('_')[0]
        name = jobs[key]
        resources = dict(p.split('=', 1) for p in tres.split(',') if '=' in p)
        gpus = int(resources.get('gres/gpu', 0))
        states[name][state.split()[0]] += 1
        rows.append(dict(name=name, job=jid, partition=part, qos=qos, state=state, seconds=int(seconds),
                         cores=int(cores), gpus=gpus, exit=exitcode, nodes=nodes))
    for key, name in jobs.items():
        print(f'{key} {name:<21}', ', '.join(f'{n} {s}' for s, n in states[name].items()) or 'no accounting yet')
    gpu, cpu = [sum(r['seconds'] * r[unit] for r in rows) / 3600 for unit in ('gpus', 'cores')]
    cost = 0.20 * gpu + 0.002 * cpu
    print(f'{gpu:.3f} GPU-h, {cpu:.3f} CPU-h, CHF {cost:.3f}')
    # Rows renamed '<name>-attemptK' are an earlier, failed submission: counted in the spend, not outstanding.
    failed = [name for name in jobs.values() if name not in SUPPORT and '-attempt' not in name
              and set(states[name]) != {'COMPLETED'}]
    print('Reports verified' if (DATA / 'verified.json').is_file() else 'Report verification pending')
    return dict(allocations=rows, gpu_hours=gpu, cpu_hours=cpu, CHF=cost, outstanding=failed)


def finish(stats):
    dest = DATA / 'accounting.json'
    dest.write_text(json.dumps(stats, indent=2) + '\n')
    now = datetime.now().strftime('%Y-%m-%d %H:%M')
    gpu, cpu = stats['gpu_hours'], stats['cpu_hours']
    total = PRIOR_CHF + stats['CHF']
    verified = DATA / 'verified.json'
    if verified.exists():
        results = json.loads(verified.read_text())['tasks']
        scores = ', '.join(f"{task} {row['B_accuracy']:.2%}" for task, row in results.items())
        outcome = f"All three reports passed the final checks. Full-run accuracy on B was {scores}."
    else:
        outcome = 'The report audit has no completion record.'
    if stats['outstanding']:
        outcome += ' Check the following jobs in the allocation log — ' + ', '.join(stats['outstanding']) + '.'
    event = (f"\n**{now}** · Adaptive stopping with the Sudoku checkpoint without carry injection, on sciCORE. "
             f"Maze and GSM8K reuse the first replication's recordings. {outcome} "
             f"Through the final verification jobs, {gpu:.3f} GPU-h and {cpu:.3f} CPU-h cost CHF {stats['CHF']:.3f}, "
             f"bringing Pablo’s recorded total to about CHF {total:.3f}. "
             "[Allocations](settled_wrong_detection/adaptive_stopping_replication_without_injection/data/accounting.json) · "
             "[Study](settled_wrong_detection/adaptive_stopping_replication_without_injection/AGENTS.md)\n")
    note = PABLO / 'RESEARCH_NOTEBOOK.md'
    if event.split(' · ', 1)[1] not in note.read_text():
        with note.open('a') as handle:
            handle.write(event)
    plan = PABLO / 'RESEARCH_PLAN.md'
    source = plan.read_text()
    pending = 'The replication with the Sudoku checkpoint without carry injection is running on sciCORE.'
    if pending in source:
        plan.write_text(source.replace(pending, outcome, 1))
    if stats['outstanding'] or not verified.exists():
        raise SystemExit('Check accounting.json for unfinished jobs')


if __name__ == '__main__':
    stats = accounting()
    if sys.argv[1:] == ['--finish']:
        finish(stats)
