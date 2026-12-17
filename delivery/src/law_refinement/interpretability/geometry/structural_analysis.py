"""Observational structure contrasts with position and output-token controls."""

import argparse
import ast
import builtins
from collections import deque
import csv
import json
from pathlib import Path
import sys

import numpy as np


def write_csv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def contrast(values,treatment,control,strata):
    valid=np.isfinite(values)&(treatment|control)
    if not valid.any():return float('nan'),0
    _,group=np.unique(strata[valid],return_inverse=True)
    a=treatment[valid].astype(float);b=control[valid].astype(float)
    n_a=np.bincount(group,weights=a);n_b=np.bincount(group,weights=b)
    sum_a=np.bincount(group,weights=values[valid]*a)
    sum_b=np.bincount(group,weights=values[valid]*b)
    matched=(n_a>0)&(n_b>0)
    if not matched.any():return float('nan'),0
    weights=np.minimum(n_a[matched],n_b[matched])
    effects=sum_a[matched]/n_a[matched]-sum_b[matched]/n_b[matched]
    return float(np.average(effects,weights=weights)),int(weights.sum())


def geodesics(grid):
    side=int(np.sqrt(len(grid)))
    result=np.full((len(grid),len(grid)),np.inf)
    for start,value in enumerate(grid):
        if value==1:
            continue
        result[start,start]=0
        queue=deque([start])
        while queue:
            cell=queue.popleft();r,c=divmod(cell,side)
            neighbors=[]
            if r:neighbors.append(cell-side)
            if r+1<side:neighbors.append(cell+side)
            if c:neighbors.append(cell-1)
            if c+1<side:neighbors.append(cell+1)
            for other in neighbors:
                if grid[other]!=1 and not np.isfinite(result[start,other]):
                    result[start,other]=result[start,cell]+1;queue.append(other)
    return result


def math_positions(code,ids,tokenizer):
    try:
        tree=ast.parse(code)
    except (SyntaxError,ValueError):
        return None,'invalid_python'
    encoded=tokenizer.encode(code,add_special_tokens=False)
    if encoded.ids!=ids:
        return None,'noncanonical_tokenization'
    lines=code.splitlines(keepends=True)
    starts=np.cumsum([0]+[len(line) for line in lines])
    positions,names,linenos=[],[],[]
    excluded=set(dir(builtins))|{'simple_math_problem'}
    for node in ast.walk(tree):
        if not isinstance(node,ast.Name) or node.id in excluded or not node.id.isascii():
            continue
        line=lines[node.lineno-1]
        offset=len(line.encode('utf8')[:node.col_offset].decode('utf8'))
        begin=int(starts[node.lineno-1])+offset
        candidates=[i for i,(a,b) in enumerate(encoded.offsets) if a<=begin<b]
        if candidates:
            positions.append(candidates[0]);names.append(node.id);linenos.append(node.lineno)
    if len(set(positions))<4:
        return None,'too_few_identifier_occurrences'
    unique={}
    for position,name,line in zip(positions,names,linenos):unique[position]=(name,line)
    positions=sorted(unique)
    return (np.array(positions),np.array([unique[p][0] for p in positions]),
            np.array([unique[p][1] for p in positions])),'ok'


def graphs(projected):
    # Time x position x projected coordinate. Remove the global displacement first.
    delta=np.diff(projected,axis=0).astype(np.float64)
    delta-=delta.mean(1,keepdims=True)
    common=delta.transpose(1,0,2).reshape(len(projected[0]),-1)
    fluctuating=delta-delta.mean(0,keepdims=True)
    fluctuating=fluctuating.transpose(1,0,2).reshape(len(projected[0]),-1)
    scale=np.linalg.norm(projected.transpose(1,0,2).reshape(len(projected[0]),-1),axis=-1)
    output={}
    for name,x in [('vector_global_removed',common),('vector_fluctuation',fluctuating)]:
        norms=np.linalg.norm(x,axis=-1)
        valid=norms>np.maximum(scale*1.e-7,1.e-12)
        normalized=x/np.maximum(norms[:,None],1.e-30)
        matrix=normalized@normalized.T
        matrix[~valid,:]=np.nan;matrix[:,~valid]=np.nan
        output[name]=matrix
    return output


def main():
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path)
    root=parser.parse_args().root
    final=root/'reports/final';maps=root/'reports/compact_data/structural_maps'
    maps.mkdir(parents=True,exist_ok=True)
    rows,coverage=[],[]
    from tokenizers import Tokenizer
    from law_refinement.interpretability.native import tokenizer_path
    token_path=tokenizer_path()
    tokenizer=Tokenizer.from_file(str(token_path))
    for task in ['math','sudoku','maze']:
        output=root/'results'/task
        protocol=json.loads((output/'protocol.json').read_text())
        names=[protocol['points'][i] for i in protocol['readouts']]
        ordinal=0
        for batch in sorted((output/'baseline').glob('batch_*')):
            if not (batch/'projected.npy').exists():continue
            projected=np.load(batch/'projected.npy',mmap_mode='r')
            records=json.loads((batch/'records.json').read_text())
            with np.load(batch/'measurements.npz') as data:
                tokens=data['tokens'];prefixes=data['prefix_lengths']
            for i,record in enumerate(records):
                prefix=int(prefixes[i]);end=tokens.shape[-1]
                if task=='math':
                    eos=np.flatnonzero(tokens[i,-1,prefix:]==protocol['eos_token'])
                    if len(eos):end=prefix+eos[0]
                    ids=tokens[i,-1,prefix:end].tolist()
                    result,status=math_positions(record['final']['code'],ids,tokenizer)
                    coverage.append(dict(task=task,id=record['id'],status=status))
                    if result is None:
                        ordinal+=1;continue
                    relative,identifiers,lines=result
                elif task=='sudoku':
                    relative=np.flatnonzero(np.asarray(record['grid'])==0)
                else:
                    relative=np.flatnonzero(np.asarray(record['grid'])==2)
                positions=prefix+relative
                final_tokens=tokens[i,-1,positions]
                a,b=np.triu_indices(len(positions),1)
                distance=positions[b]-positions[a]
                same_token=(final_tokens[a]==final_tokens[b]).astype(int)
                contrasts={}
                if task=='sudoku':
                    rr,cc=relative//10,relative%10
                    same_row=rr[a]==rr[b];same_col=cc[a]==cc[b]
                    same_box=(rr[a]//3==rr[b]//3)&(cc[a]//3==cc[b]//3)
                    nonpeer=~(same_row|same_col|same_box)
                    strata=distance*2+same_token
                    contrasts['sudoku_row_exact_distance']=(same_row&~same_box,nonpeer,strata)
                    contrasts['sudoku_box_exact_distance']=(same_box&~same_row&~same_col,nonpeer,strata)
                    contrasts['sudoku_column_coarse_distance']=(same_col&~same_box,nonpeer,(distance//10)*2+same_token)
                elif task=='maze':
                    side=int(np.sqrt(len(record['grid'])))
                    rr,cc=relative//side,relative%side
                    manhattan=np.abs(rr[a]-rr[b])+np.abs(cc[a]-cc[b])
                    path=geodesics(record['grid'])[relative[a],relative[b]]
                    near=(manhattan>=2)&(manhattan<=6)
                    strata=(manhattan*1000+distance)*2+same_token
                    contrasts['maze_direct_vs_detour']=(near&(path==manhattan),near&(path>=manhattan+4)&np.isfinite(path),strata)
                    contrasts['maze_connected_vs_disconnected']=(near&np.isfinite(path),near&~np.isfinite(path),strata)
                else:
                    same=(identifiers[a]==identifiers[b])&(lines[a]!=lines[b])
                    other=(identifiers[a]!=identifiers[b])&(lines[a]!=lines[b])
                    bins=np.floor(np.log2(np.maximum(distance,1))).astype(int)
                    contrasts['math_same_identifier_distance_bin']=(same,other,bins)
                    contrasts['math_same_identifier_token_control']=(same,other,bins*2+same_token)
                saved={}
                for window,start in [('whole',0),('after_initial_eighth',len(projected[i])//8)]:
                    for readout,name in enumerate(names):
                        x=np.asarray(projected[i,start:,readout],dtype=np.float32)[:,positions]
                        for metric,matrix in graphs(x).items():
                            values=matrix[a,b]
                            for relation,(treatment,control,strata) in contrasts.items():
                                effect,n=contrast(values,treatment,control,strata)
                                rows.append(dict(task=task,id=record['id'],point=name,window=window,
                                    metric=metric,relation=relation,effect=effect,matched_pairs=n,
                                    split='discovery' if ordinal<64 else 'confirmation',
                                    correct=record['final']['correct']))
                            if window=='after_initial_eighth' and readout==1:
                                saved[metric]=matrix.astype(np.float32)
                np.savez_compressed(maps/(task+'_'+record['id']+'.npz'),positions=positions,
                                    relative_positions=relative,**saved)
                ordinal+=1
                if ordinal%16==0:print('STRUCTURE',task,ordinal,flush=True)
        print('STRUCTURE_FINISHED',task,ordinal,flush=True)
    write_csv(final/'structural_effects_by_problem.csv',rows)
    write_csv(final/'math_structure_coverage.csv',coverage)


if __name__=='__main__':main()
