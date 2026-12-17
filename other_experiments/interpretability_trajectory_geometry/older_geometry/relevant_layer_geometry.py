"""Full-width final-layer geometry on a common task-relevant position sample."""

import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);root=parser.parse_args().root
    from law_refinement.interpretability.geometry.extract_core import masks,write_csv
    similarities=[];dimensions=[]
    for task in ['math','sudoku','maze']:
        output=root/'results'/task;protocol=json.loads((output/'protocol.json').read_text())
        vectors=[];ids=[];positions=[];tokens=[]
        for batch in sorted((output/'baseline').glob('batch_*')):
            if not (batch/'layer_features.npy').exists():continue
            layers=np.load(batch/'layer_features.npy',mmap_mode='r')
            records=json.loads((batch/'records.json').read_text())
            with np.load(batch/'measurements.npz') as data:
                for i,record in enumerate(records):
                    _,keep=masks(task,record,data['tokens'][i],int(data['prefix_lengths'][i]),protocol['eos_token'])
                    tracked=data['tracked_positions'][i];selected=keep[tracked]
                    vectors.append(np.asarray(layers[i,-1])[:,selected].transpose(1,0,2))
                    ids.extend([record['id']]*int(selected.sum()));positions.extend(tracked[selected])
                    tokens.extend(data['tokens'][i,-1,tracked[selected]])
        x=np.concatenate(vectors)
        chosen=np.random.default_rng(271828).choice(len(x),min(512,len(x)),replace=False)
        x=x[chosen];sample_ids=np.asarray(ids)[chosen];sample_positions=np.asarray(positions)[chosen]
        np.savez_compressed(root/'reports/compact_data'/f'{task}_final_layer_cka_inputs.npz',vectors=x,
            ids=sample_ids,positions=sample_positions,tokens=np.asarray(tokens)[chosen],points=np.asarray(protocol['points']))
        grams=[];u_grams=[]
        for index,point in enumerate(protocol['points']):
            values=x[:,index].astype(float)
            for normalization in ['raw','unit_norm']:
                y=values if normalization=='raw' else values/np.maximum(np.linalg.norm(values,axis=-1,keepdims=True),1e-12)
                centered=y-y.mean(0);gram=centered@centered.T
                eig=np.maximum(np.linalg.eigvalsh(gram),0);total=eig.sum()
                dimensions.append(dict(task=task,point=point,normalization=normalization,n_rows=len(x),
                    n_problems=len(set(sample_ids)),participation_ratio=total**2/np.square(eig).sum(),
                    d90=int((np.cumsum(eig[::-1])<.9*total).sum()+1)))
                if normalization=='raw':
                    grams.append(gram/np.linalg.norm(gram))
                    np.fill_diagonal(gram,0);n=len(gram);s=gram.sum(1)
                    gram-=s[:,None]/(n-2)+s[None,:]/(n-2);gram+=s.sum()/((n-1)*(n-2))
                    np.fill_diagonal(gram,0);u_grams.append(gram/np.linalg.norm(gram))
        for a,point_a in enumerate(protocol['points']):
            for b in range(a+1,len(grams)):
                similarities.append(dict(task=task,condition='baseline',step_a=protocol['steps'],step_b=protocol['steps'],
                    point_a=point_a,point_b=protocol['points'][b],n_rows=len(x),n_problems=len(set(sample_ids)),
                    cka=float((grams[a]*grams[b]).sum()),cka_u_centered=float((u_grams[a]*u_grams[b]).sum())))
        print('RELEVANT_LAYER_GEOMETRY_DONE',task,flush=True)
    write_csv(root/'reports/final/relevant_layer_cka.csv',similarities)
    write_csv(root/'reports/final/population_representation_dimensions.csv',dimensions)


if __name__=='__main__':main()
