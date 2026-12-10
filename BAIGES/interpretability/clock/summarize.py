"""Fit a time rule on discovery inputs, evaluate unchanged on confirmation inputs."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from BAIGES.interpretability.clock.metrics import candidates


def interval(values, seed, repeats):
    x=np.asarray(values,dtype=float)
    rng=np.random.default_rng(seed)
    estimates=[]
    for start in range(0,repeats,100):
        indices=rng.integers(0,len(x),size=(min(100,repeats-start),len(x)))
        estimates.extend(x[indices].mean(1))
    return np.quantile(estimates,[.025,.975])


def summarize(output,protocol):
    output=Path(output); frames=[];sums={};counts={};outcomes=[];probes=[]
    rules=candidates(protocol)
    for batch in sorted(output.glob('batch_*')):
        if not (batch/'complete.json').exists():continue
        frame=pd.DataFrame(json.loads((batch/'keys.json').read_text()))
        with np.load(batch/'costs.npz') as data:
            for index in range(len(rules)):
                frame[f'cost_{index}']=data['costs'][:,index]
                frame[f'clipped_{index}']=data['clipped'][:,index]
        frames.append(frame)
        outcomes.extend(json.loads((batch/'outcomes.json').read_text()))
        probes.extend(json.loads((batch/'probes.json').read_text()))
        c=json.loads((batch/'surface_counts.json').read_text())
        with np.load(batch/'surface_sums.npz') as data:
            for key in data.files:
                sums[key]=sums.get(key,0)+data[key]
                counts[key]=counts.get(key,0)+c[key]
    data=pd.concat(frames,ignore_index=True)
    grouping=['family','a','b','point','scope','metric']
    selected=[];evaluated=[]
    for key,group in data.groupby(grouping,sort=True):
        discover=group[group.split=='discovery'];confirm=group[group.split=='confirmation']
        if not len(discover) or not len(confirm):continue
        choices=[0,1]
        for kind in ['shift','power']:
            indices=[i for i,(name,_) in enumerate(rules) if name==kind]
            scores=[discover[f'cost_{i}'].mean() for i in indices]
            # Parameter selection never inspects confirmation inputs.
            best=indices[int(np.argmin(scores))];choices.append(best)
            selected.append(dict(zip(grouping,key),rule=kind,parameter=rules[best][1],
                discovery_n=len(discover),discovery_mean=float(min(scores))))
        base=confirm.cost_0.to_numpy()
        for index in choices:
            values=confirm[f'cost_{index}'].to_numpy()
            difference=values-base
            low,high=interval(difference,20261207,protocol['bootstrap_repeats'])
            evaluated.append(dict(zip(grouping,key),rule=rules[index][0],parameter=rules[index][1],
                confirmation_n=len(confirm),discovery_n=len(discover),mean_cost=float(values.mean()),
                same_clock_mean=float(base.mean()),difference_from_same_clock=float(difference.mean()),
                difference_ci_low=float(low),difference_ci_high=float(high),
                oracle_mean=float(confirm.oracle.mean()),mean_clipped_fraction=float(confirm[f'clipped_{index}'].mean()),
                median_near_width=float(confirm.median_near_width.median()),
                median_row_contrast=float(confirm.median_row_contrast.median()),
                same_final_tokens_fraction=float(confirm.same_final_tokens.mean())))
    pd.DataFrame(selected).to_csv(output/'fitted_rules.csv',index=False)
    pd.DataFrame(evaluated).to_csv(output/'confirmation_results.csv',index=False)
    pd.DataFrame(probes).to_csv(output/'fixed_input_controls.csv',index=False)
    pd.DataFrame([dict(id=r['id'],split=r['split'],config=r['config'],**r['final']) for r in outcomes]).to_csv(output/'outcomes.csv',index=False)
    np.savez_compressed(output/'mean_surfaces.npz',**{key:(value/counts[key]).astype(np.float32) for key,value in sums.items()})
    (output/'surface_counts.json').write_text(json.dumps(counts,indent=2)+'\n')
    summary=dict(problems=len(json.loads((output/'cohort.json').read_text())),trajectories=len(outcomes),
        evaluated_groups=len(evaluated),fixed_input_controls=len(probes),
        confirmation_used_for_fitting=False,
        intervals='paired problem bootstrap conditional on frozen discovery fit; exploratory multiple comparisons',
        units='relative full-width Frobenius distance or cosine distance, not accuracy')
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('CONFIRMATION_ANALYSIS_COMPLETE',json.dumps(summary),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path);args=parser.parse_args()
    summarize(args.output,json.loads((args.output/'protocol.json').read_text()))
