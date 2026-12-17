"""Full-width temporal dimensions and paired clock controls on the dense cohort."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def interval(values):
    values = np.asarray(values)
    rng = np.random.default_rng(20261201)
    indices = rng.integers(0, len(values), size=(1500, len(values)))
    return np.quantile(np.median(values[indices], axis=1), [.025, .975])


def spectrum(x):
    centered = x - x.mean(-2, keepdims=True)
    gram = centered @ centered.swapaxes(-1, -2)
    eigenvalues = np.maximum(np.linalg.eigvalsh(gram), 0)
    total = eigenvalues.sum(-1)
    energy = np.square(x).sum((-1,-2))
    active = total > np.maximum(energy*1.e-12, 1.e-25)
    pr = np.divide(total**2, np.square(eigenvalues).sum(-1),
                   out=np.zeros_like(total), where=active)
    cumulative = np.cumsum(eigenvalues[...,::-1], axis=-1)
    d90 = np.where(active, (cumulative < .9*total[...,None]).sum(-1)+1, 0)
    return pr, d90, np.divide(total, energy, out=np.zeros_like(total), where=energy>0)


def relevant(task, row, tokens, tracked, prefix, eos):
    if task == 'math':
        ends = np.flatnonzero((tokens[-1] == eos) & (np.arange(len(tokens[-1])) >= prefix))
        return tracked <= (ends[0] if len(ends) else len(tokens[-1])-1)
    grid = np.asarray(row['grid'])
    return grid[tracked-prefix] == (0 if task=='sudoku' else 2)


def load_dense(root, condition, task, protocol):
    cases = []
    for batch in sorted((root/condition).glob('batch_*')):
        if not (batch/'features.npy').exists() or not (batch/'complete.json').exists():
            continue
        features = np.load(batch/'features.npy', mmap_mode='r')
        rows = json.loads((batch/'records.json').read_text())
        with np.load(batch/'measurements.npz') as data:
            tracked = data['tracked_positions']
            tokens = data['tokens']
            prefixes = data['prefix_lengths']
            times = data['times']
        for i, row in enumerate(rows):
            keep = relevant(task,row,tokens[i],tracked[i],int(prefixes[i]),protocol['eos_token'])
            cases.append(dict(id=row['id'], row=row, features=features[i], keep=keep,
                              positions=tracked[i], times=times))
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root
    final = root/'reports/final'
    archive = root/'reports/compact_data'
    final.mkdir(exist_ok=True); archive.mkdir(exist_ok=True)
    details, dimensions, alignment = [], [], []
    for task in ['math','sudoku','maze']:
        output = root/'results'/task
        protocol = json.loads((output/'protocol.json').read_text())
        names = [protocol['points'][i] for i in protocol['readouts']]
        cohorts = {c:load_dense(output,c,task,protocol)
                   for c in ['baseline','double_budget','independent_prior']}
        for condition, cases in cohorts.items():
            for ordinal, case in enumerate(cases):
                x = np.asarray(case['features'],dtype=np.float64).transpose(1,2,0,3)
                x = x[:,case['keep']]
                if not x.shape[1]:
                    continue
                steps = x.shape[2]
                for window,start in [('whole',0),('after_initial_eighth',steps//8),('final_half',steps//2)]:
                    selected = x[:,:,start:]
                    pr,d90,variance = spectrum(selected)
                    normalized = selected/np.maximum(np.linalg.norm(selected,axis=-1,keepdims=True),1.e-12)
                    angular_pr,_,_ = spectrum(normalized)
                    changes = np.diff(selected,axis=2)
                    path = np.linalg.norm(changes,axis=-1).sum(-1)
                    displacement = np.linalg.norm(selected[:,:,-1]-selected[:,:,0],axis=-1)
                    for i,name in enumerate(names):
                        details.append(dict(task=task,condition=condition,id=case['id'],point=name,
                            window=window,n_positions=int(case['keep'].sum()),
                            mean_pr=float(pr[i].mean()),mean_d90=float(d90[i].mean()),
                            mean_angular_pr=float(angular_pr[i].mean()),
                            active_fraction=float((pr[i]>0).mean()),
                            relative_variance=float(variance[i].mean()),
                            path_rms=float(path[i].mean()/np.sqrt(selected.shape[-1])),
                            displacement_rms=float(displacement[i].mean()/np.sqrt(selected.shape[-1])),
                            correct=case['row']['final']['correct']))
                if ordinal%32==0:
                    print('DIMENSIONS',task,condition,ordinal,flush=True)
        base = {c['id']:c for c in cohorts['baseline']}
        for condition in ['double_budget','independent_prior']:
            for case in cohorts[condition]:
                original = base[case['id']]
                a = np.asarray(original['features'],dtype=np.float64)
                b = np.asarray(case['features'],dtype=np.float64)
                keep = original['keep'] & case['keep']
                begin = len(a)//8
                for mode in ['same_pass','same_clock']:
                    indices = np.arange(len(a)) * (2 if condition=='double_budget' and mode=='same_clock' else 1)
                    paired = b[indices]
                    difference = a-paired
                    denominator = .5*(np.linalg.norm(a,axis=-1)+np.linalg.norm(paired,axis=-1))
                    relative = np.linalg.norm(difference,axis=-1)/np.maximum(denominator,1.e-12)
                    for point,name in enumerate(names):
                        alignment.append(dict(task=task,condition=condition,id=case['id'],alignment=mode,
                            point=name,mean_relative_distance=float(relative[begin:,point,keep].mean())))
        # Keep a deterministic, label-independent representative close to median late middle-layer PR.
        rows = [r for r in details if r['task']==task and r['condition']=='baseline'
                and r['window']=='after_initial_eighth' and r['point']==names[1]]
        median = np.median([r['mean_pr'] for r in rows])
        selected_id = min(rows,key=lambda r:abs(r['mean_pr']-median))['id']
        selected = base[selected_id]
        positions = np.flatnonzero(selected['keep'])
        selected_position = int(positions[len(positions)//2])
        example = dict(task=task,id=selected_id,position=int(selected['positions'][selected_position]),
            middle_point=names[1],correct=selected['row']['final']['correct'],
            selection='problem nearest median late middle-layer dimension; middle relevant tracked slot')
        arrays = {}
        for condition, cohort in cohorts.items():
            case = next(c for c in cohort if c['id']==selected_id)
            arrays[condition] = np.asarray(case['features'][:,:,selected_position,:])
        np.savez_compressed(final/f'{task}_representative_trajectory.npz',**arrays)
        (final/f'{task}_representative.json').write_text(json.dumps(example,indent=2))
        print('DEEP_COMPLETED',task,flush=True)
    for task in ['math','sudoku','maze']:
        for condition in ['baseline','double_budget','independent_prior']:
            selected = [r for r in details if r['task']==task and r['condition']==condition]
            for point in sorted({r['point'] for r in selected}):
                for window in ['whole','after_initial_eighth','final_half']:
                    group=[r for r in selected if r['point']==point and r['window']==window]
                    for metric in ['mean_pr','mean_d90','mean_angular_pr','active_fraction','relative_variance']:
                        values=[r[metric] for r in group]
                        low,high=interval(values)
                        dimensions.append(dict(task=task,condition=condition,point=point,window=window,
                            metric=metric,n=len(group),median=float(np.median(values)),ci_low=float(low),ci_high=float(high)))
    write_csv(final/'dimensions_by_problem.csv',details)
    write_csv(final/'dimension_summary.csv',dimensions)
    write_csv(final/'clock_alignment_by_problem.csv',alignment)
    print('DEEP_GEOMETRY_FINISHED',flush=True)


if __name__=='__main__':
    main()
