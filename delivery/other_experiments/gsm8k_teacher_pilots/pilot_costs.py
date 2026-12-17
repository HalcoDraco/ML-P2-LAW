"""Compare fixed-cohort editor costs using logged API usage, without API calls."""
import csv
import json
from pathlib import Path
from statistics import median

from law_refinement.paths import OUTPUTS

ROOT = OUTPUTS / 'gsm8k_teacher_pilots'  # the private pilot runs (not shipped) and the regenerated tables
SOURCE = ROOT/'runs/luna-pilot'


def cost(event):
    usage = event['usage']
    cached = usage['input_tokens_details']['cached_tokens']
    return (usage['input_tokens'] - .9*cached + 5*usage['output_tokens']) / 1e7


def summary(policy, first, retries):
    final = first | retries
    events = list(first.values()) + list(retries.values())
    usd = sum(map(cost, events))
    accepted = [e['distance'] for e in final.values() if e['reason']=='accepted']
    return dict(policy=policy, cases=len(final), retries=len(retries),
                numeric=sum('distance' in e for e in final.values()),
                accepted=len(accepted), median_edits=median(accepted),
                retry_usd=round(sum(map(cost,retries.values())),8),
                total_usd=round(usd,8), usd_per_1000_accepted=round(1000*usd/len(accepted),4))


def main():
    rows = []
    attempts = {}
    for mode in ('none','low','medium'):
        folder = SOURCE if mode=='none' else SOURCE.with_name('luna-pilot-'+mode)
        assert (folder/'drafts.jsonl').read_bytes()==(SOURCE/'drafts.jsonl').read_bytes()
        events = list(map(json.loads,(folder/'outcomes.jsonl').read_text().splitlines()))
        first, retry = [{e['index']:e for e in events if e['attempt']==n} for n in (1,2)]
        assert len(events)==len(first)+len(retry) and set(first)==set(range(200))
        assert set(retry)=={i for i,e in first.items() if e['reason'] not in ('accepted','conflict')}
        attempts[mode] = first
        rows.extend([summary(mode,first,{}),summary(mode+'+retry',first,retry)])
    # Offline replay uses an independent first answer with no feedback.
    for a,b in [('none','low'),('low','medium')]:
        fallback = {i:attempts[b][i] for i,e in attempts[a].items() if e['reason'] not in ('accepted','conflict')}
        rows.append(summary(a+'+'+b+' (replay)',attempts[a],fallback))
    with (ROOT/'luna_costs.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
