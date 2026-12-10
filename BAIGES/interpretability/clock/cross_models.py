"""Leave one task out when fitting the clock rule; never compare hidden coordinates."""

import fcntl
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from BAIGES.interpretability.clock.metrics import candidates
from BAIGES.interpretability.clock.summarize import interval


def maybe_summarize(root,protocol):
    root=Path(root)
    tasks=['math','sudoku','maze']
    if not all((root/t/'status.json').exists() and json.loads((root/t/'status.json').read_text()).get('state')=='complete' for t in tasks):
        return
    with (root/'cross_model.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        rules=candidates(protocol);frames=[]
        for task in tasks:
            for batch in sorted((root/task).glob('batch_*')):
                if not (batch/'complete.json').exists():continue
                keys=pd.DataFrame(json.loads((batch/'keys.json').read_text()))
                keep=keys.scope=='tracked'
                keys=keys.loc[keep].copy();keys['task']=task
                with np.load(batch/'costs.npz') as data:
                    for index in range(len(rules)):keys[f'cost_{index}']=data['costs'][keep,index]
                frames.append(keys)
        data=pd.concat(frames,ignore_index=True)
        results=[];grouping=['family','a','b','point','metric']
        for key,group in data.groupby(grouping,sort=True):
            for held_out in tasks:
                training=group[(group.split=='discovery')&(group.task!=held_out)]
                test=group[(group.split=='confirmation')&(group.task==held_out)]
                if not len(test):continue
                denominators=training.groupby('task').cost_0.mean()
                if len(denominators)!=2 or (denominators<1e-8).any():continue
                for kind in ['shift','power']:
                    indices=[i for i,(name,_) in enumerate(rules) if name==kind]
                    scores=[]
                    for index in indices:
                        means=training.groupby('task')[f'cost_{index}'].mean()
                        scores.append(float((means/denominators).mean()))
                    selected=indices[int(np.argmin(scores))]
                    values=test[f'cost_{selected}'].to_numpy();baseline=test.cost_0.to_numpy()
                    low,high=interval(values-baseline,20261207,protocol['bootstrap_repeats'])
                    results.append(dict(zip(grouping,key),held_out_task=held_out,rule=kind,
                        parameter=rules[selected][1],confirmation_n=len(test),mean_cost=float(values.mean()),
                        same_clock_mean=float(baseline.mean()),difference=float((values-baseline).mean()),
                        difference_ci_low=float(low),difference_ci_high=float(high),
                        source_tasks=';'.join(denominators.index),fitted_without_target_task=True))
        target=root/'cross_model_transfer.csv'
        pd.DataFrame(results).to_csv(target,index=False)
        (root/'cross_model_summary.json').write_text(json.dumps(dict(
            evaluated=len(results),target_confirmation_used_for_fitting=False,
            source='two tasks discovery only',comparison='same-clock rule',
            normalization='training-task same-clock mean; exclude mean <1e-8',
            scope='tracked input-selected output positions; no cross-model latent coordinate distances'),indent=2)+'\n')
        print('CROSS_MODEL_TRANSFER_COMPLETE',len(results),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('results',type=Path);args=parser.parse_args()
    protocol=json.loads((args.results/'math/protocol.json').read_text())
    maybe_summarize(args.results,protocol)
