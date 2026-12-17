"""Compact top-1-vertex and mixture diagnostics, with task-relevant masks."""

import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path)
    root=parser.parse_args().root
    from law_refinement.interpretability.geometry.extract_core import masks,write_csv
    columns=['entropy','effective_candidates','pmax','top1_vertex_relative_distance','native_probability_mass','fraction_pmax_ge_099']
    rows=[]
    for task in ['math','sudoku','maze']:
        output=root/'results'/task;protocol=json.loads((output/'protocol.json').read_text())
        for condition in ['baseline','double_budget','independent_prior']:
            values=[];labels=[]
            for batch in sorted((output/condition).glob('batch_*')):
                if not (batch/'complete.json').exists():continue
                records=json.loads((batch/'records.json').read_text())
                with np.load(batch/'measurements.npz') as data:
                    tokens=data['tokens'];prefixes=data['prefix_lengths'];probabilities=data['probability_metrics']
                    for i,record in enumerate(records):
                        _,keep=masks(task,record,tokens[i],int(prefixes[i]),protocol['eos_token'])
                        p=probabilities[i][:,keep]
                        selected=np.stack([p[:,:,j].mean(-1) for j in [0,1,2,3,6]]+[(p[:,:,2]>=.99).mean(-1)],axis=-1)
                        values.append(selected);labels.append(record['final']['correct'])
            values=np.asarray(values,dtype=np.float32);labels=np.asarray(labels,dtype=object)
            np.savez_compressed(root/'reports/compact_data'/f'{task}_{condition}_embedding_summary.npz',values=values,columns=np.asarray(columns))
            for group,keep in [('all',np.ones(len(labels),bool)),('correct',labels==True),('wrong',labels==False)]:
                x=values[keep]
                for step in range(x.shape[1]):
                    for column,name in enumerate(columns):
                        y=x[:,step,column]
                        rows.append(dict(task=task,condition=condition,group=group,step=step+1,metric=name,n=len(y),mean=float(y.mean()),median=float(np.median(y))))
        print('EMBEDDINGS_DONE',task,flush=True)
    write_csv(root/'reports/final/embedding_mixture_summary.csv',rows)


if __name__=='__main__':main()
