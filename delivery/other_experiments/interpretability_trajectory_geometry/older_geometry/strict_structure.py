"""Stricter token-pair controls and full-width checks for structural associations."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


def main():
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path)
    root=parser.parse_args().root

    from law_refinement.interpretability.geometry.structural_analysis import contrast,geodesics,graphs,write_csv
    final=root/'reports/final'
    maps=root/'reports/compact_data/structural_maps'
    rows,fidelity=[],[]
    for task in ['math','sudoku','maze']:
        output=root/'results'/task
        protocol=json.loads((output/'protocol.json').read_text())
        vocabulary=protocol['vocabulary'];ordinal=0
        for batch in sorted((output/'baseline').glob('batch_*')):
            if not (batch/'features.npy').exists():continue
            records=json.loads((batch/'records.json').read_text())
            raw=np.load(batch/'full_states.npy',mmap_mode='r') if (batch/'full_states.npy').exists() else None
            with np.load(batch/'measurements.npz') as data:
                tokens=data['tokens'][:,-1]
            for i,record in enumerate(records):
                path=maps/(task+'_'+record['id']+'.npz')
                if not path.exists():
                    ordinal+=1;continue
                with np.load(path) as data:
                    positions=data['positions'];relative=data['relative_positions']
                    matrices={m:data[m] for m in ['vector_global_removed','vector_fluctuation']}
                a,b=np.triu_indices(len(positions),1)
                distance=positions[b]-positions[a]
                ids=tokens[i,positions].astype(np.int64)
                token_pair=np.minimum(ids[a],ids[b])*vocabulary+np.maximum(ids[a],ids[b])
                contrasts={}
                if task=='sudoku':
                    rr,cc=relative//10,relative%10
                    row=rr[a]==rr[b];col=cc[a]==cc[b]
                    box=(rr[a]//3==rr[b]//3)&(cc[a]//3==cc[b]//3)
                    control=~(row|col|box)
                    strata=distance*vocabulary**2+token_pair
                    contrasts['row_exact_distance_token_pair']=(row&~box,control,strata)
                    contrasts['box_exact_distance_token_pair']=(box&~row&~col,control,strata)
                    contrasts['column_exact_distance_token_pair']=(col&~box,control,strata)
                elif task=='maze':
                    side=int(np.sqrt(len(record['grid'])));rr,cc=relative//side,relative%side
                    manhattan=np.abs(rr[a]-rr[b])+np.abs(cc[a]-cc[b])
                    paths=geodesics(record['grid'])[relative[a],relative[b]]
                    near=(manhattan>=2)&(manhattan<=6)
                    strata=(manhattan*1000+distance)*vocabulary**2+token_pair
                    contrasts['direct_vs_detour_exact_token_pair']=(near&(paths==manhattan),near&(paths>=manhattan+4)&np.isfinite(paths),strata)
                    contrasts['connected_vs_disconnected_exact_token_pair']=(near&np.isfinite(paths),near&~np.isfinite(paths),strata)
                else:
                    from law_refinement.interpretability.geometry.structural_analysis import math_positions
                    from tokenizers import Tokenizer
                    from law_refinement.interpretability.native import tokenizer_path
                    token_path=tokenizer_path()
                    tokenizer=Tokenizer.from_file(str(token_path))
                    with np.load(batch/'measurements.npz') as data:
                        prefix=int(data['prefix_lengths'][i])
                    end=np.flatnonzero(tokens[i,prefix:]==protocol['eos_token'])
                    end=prefix+(end[0] if len(end) else len(tokens[i])-prefix)
                    parsed,status=math_positions(record['final']['code'],tokens[i,prefix:end].tolist(),tokenizer)
                    if parsed is None:raise RuntimeError('Previously parsed math case changed')
                    _,identifiers,lines=parsed
                    same=(identifiers[a]==identifiers[b])&(lines[a]!=lines[b])
                    other=(identifiers[a]!=identifiers[b])&(lines[a]!=lines[b])
                    strata=np.floor(np.log2(np.maximum(distance,1))).astype(np.int64)*vocabulary**2+token_pair
                    contrasts['same_identifier_exact_token_pair']=(same,other,strata)
                sources={'projection32':matrices}
                if raw is not None and i<len(raw):
                    x=np.asarray(raw[i,raw.shape[1]//8:,1],dtype=np.float32)[:,positions]
                    sources['full_width']=graphs(x)
                for source,source_matrices in sources.items():
                    for metric,matrix in source_matrices.items():
                        for relation,(treatment,control,strata) in contrasts.items():
                            effect,n=contrast(matrix[a,b],treatment,control,strata)
                            rows.append(dict(task=task,id=record['id'],source=source,metric=metric,
                                relation=relation,effect=effect,matched_pairs=n,
                                split='discovery' if ordinal<64 else 'confirmation',
                                correct=record['final']['correct']))
                        if source=='full_width':
                            projected=matrices[metric][a,b];exact=matrix[a,b]
                            valid=np.isfinite(projected)&np.isfinite(exact)
                            correlation=np.corrcoef(projected[valid],exact[valid])[0,1] if valid.sum()>2 else np.nan
                            fidelity.append(dict(task=task,id=record['id'],metric=metric,pairs=int(valid.sum()),
                                graph_pearson=float(correlation)))
                ordinal+=1
        print('STRICT_STRUCTURE_DONE',task,flush=True)
    write_csv(final/'structural_strict_by_problem.csv',rows)
    write_csv(final/'projection_fidelity.csv',fidelity)


if __name__=='__main__':main()
