"""Retain milestone vectors and aggregate spatial offsets before raw-state cleanup."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np


def main():
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path)
    root=parser.parse_args().root
    archive=root/'reports/compact_data';vectors=archive/'milestone_vectors'
    vectors.mkdir(exist_ok=True)
    offsets=[]
    for task in ['math','sudoku','maze']:
        output=root/'results'/task
        protocol=json.loads((output/'protocol.json').read_text())
        for batch in sorted((output/'baseline').glob('batch_*')):
            if not (batch/'features.npy').exists():continue
            rows=json.loads((batch/'records.json').read_text())
            features=np.load(batch/'features.npy',mmap_mode='r')
            passes=np.array(sorted(set([1,2,4,8,16,32,64,features.shape[1]]) & set(range(1,features.shape[1]+1))))
            with np.load(batch/'measurements.npz') as data:
                np.savez_compressed(vectors/f'{task}_{batch.name}.npz',
                    vectors=np.asarray(features[:,passes-1]),passes=passes,
                    tracked_positions=data['tracked_positions'],prefix_lengths=data['prefix_lengths'],
                    final_tokens=data['tokens'][:,-1],ids=np.asarray([r['id'] for r in rows]),
                    points=np.asarray([protocol['points'][i] for i in protocol['readouts']]))
            if task=='math':continue
            for row in rows:
                with np.load(archive/'structural_maps'/f'{task}_{row["id"]}.npz') as data:
                    positions=data['relative_positions'];matrix=data['vector_fluctuation']
                side=10 if task=='sudoku' else 20
                r,c=positions//side,positions%side
                a,b=np.indices(matrix.shape);keep=(a!=b)&np.isfinite(matrix)
                dr=(r[b]-r[a])[keep];dc=(c[b]-c[a])[keep];values=matrix[keep]
                selected=(np.abs(dr)<=8)&(np.abs(dc)<=8)
                key=(dr[selected]+8)*17+dc[selected]+8
                sums=np.bincount(key,weights=values[selected],minlength=289)
                counts=np.bincount(key,minlength=289)
                for k in np.flatnonzero(counts):
                    offsets.append(dict(task=task,id=row['id'],dr=int(k//17-8),dc=int(k%17-8),
                        mean=float(sums[k]/counts[k]),pairs=int(counts[k])))
        print('EXTRAS_DONE',task,flush=True)
    with (root/'reports/final/spatial_offsets_by_problem.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(offsets[0]));writer.writeheader();writer.writerows(offsets)
    (archive/'milestone_vectors/README.json').write_text(json.dumps(dict(
        cohort='First 128 baseline examples, selected without labels',
        vectors='Full-width FP32 at input, middle block, last block and carry; 16 fixed output positions',
        passes='Powers of two and final pass; earlier and intervening full vectors discarded',
        spatial_offsets='Descriptive projected movement cosine after global and temporal mean removal; no distance/token matching')))


if __name__=='__main__':main()
