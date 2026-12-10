"""Generate numerical tables and position graphs from completed atomic shards."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from BAIGES.interpretability.geometry.measure import SCALARS, cka, dimension_from_gram
from BAIGES.interpretability.runtime import atomic_json


def write_csv(path,rows):
    if not rows:
        return
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def fixed_content(tokens,prefix,eos):
    positions=np.arange(tokens.shape[-1])
    mask=positions>=prefix
    if eos is not None:
        ends=np.flatnonzero((tokens[-1]==eos)&mask)
        if len(ends):
            mask &= positions<=ends[0]
    return mask


def summarize(output):
    output=Path(output)
    protocol=json.loads((output/"protocol.json").read_text())
    eos=protocol.get("eos_token")
    tables=output/"tables"; tables.mkdir(exist_ok=True)
    population,dimensions,cka_rows,labels,content_rows=[],[],[],[],[]
    for condition in ["baseline","double_budget","independent_prior"]:
        batches=sorted((output/condition).glob("batch_*"))
        totals={}
        content_totals=None
        feature_blocks=[]
        feature_masks=[]
        layer_blocks=[]
        layer_steps=None
        for batch in batches:
            if not (batch/"complete.json").exists():
                continue
            records=json.loads((batch/"records.json").read_text())
            with np.load(batch/"measurements.npz") as data:
                scalar=data["scalars"]
                movements=data["position_relative"]
                tokens=data["tokens"]
                prefixes=data["prefix_lengths"]
                for i,row in enumerate(records):
                    content=fixed_content(tokens[i],int(prefixes[i]),eos)
                    selected=movements[i][:,:,content]
                    # The first displacement is deliberately undefined.
                    mean=selected[1:].mean(-1)
                    p90=np.quantile(selected[1:],.9,axis=-1)
                    value=np.stack([mean,p90],-1).astype(np.float64)
                    if content_totals is None:
                        content_totals=[value.copy(),value**2,1]
                    else:
                        content_totals[0]+=value
                        content_totals[1]+=value**2
                        content_totals[2]+=1
                for group,selection in [
                    ("all",np.ones(len(records),dtype=bool)),
                    ("correct",np.array([r["final"]["correct"] is True for r in records])),
                    ("wrong",np.array([r["final"]["correct"] is False for r in records])),
                ]:
                    values=scalar[selection].astype(np.float64)
                    finite=np.isfinite(values)
                    sums=np.where(finite,values,0).sum(0)
                    squares=np.where(finite,values**2,0).sum(0)
                    counts=finite.sum(0)
                    if group not in totals:
                        totals[group]=[sums,squares,counts]
                    else:
                        for old,new in zip(totals[group],[sums,squares,counts]):
                            old+=new
                for row in records:
                    labels.append(dict(condition=condition,id=row["id"],
                        correct=row["final"]["correct"],status=row["final"]["status"],
                        label_kind=row["final"].get("label_kind","valid_shortest_path")))
                if not (batch/"features.npy").exists():
                    continue
                features=np.load(batch/"features.npy",mmap_mode="r")
                feature_blocks.append(features)
                layer_blocks.append(np.load(batch/"layer_features.npy",mmap_mode="r"))
                layer_steps=data["layer_steps"]
                tracked=data["tracked_positions"]
                feature_masks.append(np.stack([fixed_content(tokens[i],int(prefixes[i]),eos)[tracked[i]]
                                               for i in range(len(records))]))
                graph_dir=tables/"position_graphs"/condition
                graph_dir.mkdir(parents=True,exist_ok=True)
                for i,row in enumerate(records):
                    points=np.asarray(features[i],dtype=np.float64) # step, readout, position, width
                    gram=np.einsum("srpd,trpd->rpst",points,points)
                    pr,d90,total=dimension_from_gram(gram)
                    delta=np.diff(points,axis=0)
                    path=np.linalg.norm(delta,axis=-1).sum(0)
                    direct=np.linalg.norm(points[-1]-points[0],axis=-1)
                    unit=points/np.maximum(np.linalg.norm(points,axis=-1,keepdims=True),1.e-12)
                    unit_gram=np.einsum("srpd,trpd->rpst",unit,unit)
                    unit_pr,unit_d90,_=dimension_from_gram(unit_gram)
                    for readout,point in enumerate(protocol["readouts"]):
                        for j,position in enumerate(tracked[i]):
                            dimensions.append(dict(condition=condition,id=row["id"],
                                point=protocol["points"][point],position=int(position),
                                participation_ratio=float(pr[readout,j]),d90=int(d90[readout,j]),
                                angular_pr=float(unit_pr[readout,j]),angular_d90=int(unit_d90[readout,j]),
                                temporal_variance=float(total[readout,j]/max(len(points)-1,1)),path_length=float(path[readout,j]),
                                hidden_width=points.shape[-1],path_rms=float(path[readout,j]/np.sqrt(points.shape[-1])),
                                displacement=float(direct[readout,j]),steps=len(points),
                                correct=row["final"]["correct"]))
                    # Save generic graphs on all generated positions. Task relations enter only later analysis.
                    positions=np.arange(int(prefixes[i]),tokens.shape[-1])
                    graphs=[]; active=[]
                    for point in protocol["readouts"]:
                        speed=movements[i,1:,point,:][:,positions].astype(np.float64)
                        residual=speed-speed.mean(1,keepdims=True)
                        residual-=residual.mean(0,keepdims=True)
                        norms=np.linalg.norm(residual,axis=0)
                        valid=norms>1.e-12
                        graph=(residual.T@residual)/np.maximum(norms[:,None]*norms[None,:],1.e-25)
                        graph[~valid,:]=np.nan; graph[:,~valid]=np.nan
                        graphs.append(graph.astype(np.float32)); active.append(valid)
                    np.savez_compressed(graph_dir/(row["id"]+".npz"),
                        positions=positions,correlation=np.stack(graphs),active=np.stack(active),
                        vector_coherence=data['vector_coherence'][i][:,positions][:,:,positions],
                        fixed_content=fixed_content(tokens[i],int(prefixes[i]),eos)[positions])
        if content_totals is not None:
            sums,squares,n=content_totals
            means=sums/n
            variance=np.maximum(0,(squares-sums*means)/max(n-1,1))
            for step in range(len(means)):
                for point,name in enumerate(protocol["points"]):
                    for j,metric in enumerate(["mean_relative","p90_relative"]):
                        content_rows.append(dict(condition=condition,step=step+2,point=name,
                            metric=metric,n=n,mean=float(means[step,point,j]),
                            std=float(np.sqrt(variance[step,point,j]))))
        for group,(sums,squares,counts) in totals.items():
            means=np.divide(sums,counts,out=np.full_like(sums,np.nan),where=counts>0)
            variance=np.divide(squares-sums*means,counts-1,out=np.full_like(sums,np.nan),where=counts>1)
            for step in range(len(means)):
                for point,name in enumerate(protocol["points"]):
                    for metric,column in enumerate(SCALARS):
                        population.append(dict(condition=condition,group=group,scope="fixed_generated_window",step=step+1,
                            point=name,metric=column,n=int(counts[step,point,metric]),
                            mean=float(means[step,point,metric]),
                            std=float(np.sqrt(max(0,variance[step,point,metric])))
                            if np.isfinite(variance[step,point,metric]) else float("nan")))
        if feature_blocks:
            # Exact unprojected hidden vectors, matching rows, and bounded memory.
            # Multiple positions of one problem remain one statistical cluster.
            frames=np.concatenate(feature_blocks,axis=0)
            steps=frames.shape[1]
            milestones=sorted({0,steps-1,*[x-1 for x in [2,4,8,16,32,64,128] if x<=steps]})
            observations=frames.shape[0]*frames.shape[3]
            # Apply the same retrospective content mask to every compared frame.
            eligible=np.flatnonzero(np.concatenate(feature_masks).reshape(-1))
            indices=np.random.default_rng(271828).choice(eligible,min(512,len(eligible)),replace=False)
            def frame(step,readout):
                return frames[:,step,readout].reshape(observations,-1)[indices]
            # Precompute ordinary and U-centered Gram matrices once per layer.
            for milestone,step in enumerate(layer_steps):
                ordinary_grams,unbiased_grams=[],[]
                for point in range(len(protocol['points'])):
                    x=np.concatenate([block[:,milestone,point] for block in layer_blocks],axis=0)
                    x=x.reshape(observations,-1)[indices].astype(np.float64)
                    x-=x.mean(0)
                    gram=x@x.T
                    norm=np.linalg.norm(gram)
                    ordinary_grams.append(gram/max(norm,1.e-30))
                    np.fill_diagonal(gram,0)
                    n=len(gram)
                    if n>3:
                        rowsum=gram.sum(1)
                        gram-=rowsum[:,None]/(n-2)+rowsum[None,:]/(n-2)
                        gram+=rowsum.sum()/((n-1)*(n-2))
                        np.fill_diagonal(gram,0)
                    norm=np.linalg.norm(gram)
                    unbiased_grams.append(gram/max(norm,1.e-30))
                ordinary_grams=np.stack(ordinary_grams).reshape(len(protocol['points']),-1)
                unbiased_grams=np.stack(unbiased_grams).reshape(len(protocol['points']),-1)
                ordinary=ordinary_grams@ordinary_grams.T
                unbiased=unbiased_grams@unbiased_grams.T
                for a in range(len(protocol['points'])):
                    for b in range(a+1,len(protocol['points'])):
                        cka_rows.append(dict(condition=condition,step_a=int(step),step_b=int(step),
                            point_a=protocol['points'][a],point_b=protocol['points'][b],
                            n_rows=len(indices),cka=float(ordinary[a,b]),cka_u_centered=float(unbiased[a,b])))
            for readout,point in enumerate(protocol["readouts"]):
                for a,b in zip(milestones[:-1],milestones[1:]):
                    ordinary,unbiased=cka(frame(a,readout),frame(b,readout))
                    cka_rows.append(dict(condition=condition,step_a=a+1,step_b=b+1,
                        point_a=protocol["points"][point],point_b=protocol["points"][point],
                        n_rows=len(indices),cka=ordinary,cka_u_centered=unbiased))
            del frames,feature_blocks,layer_blocks
    write_csv(tables/"population_dynamics.csv",population)
    write_csv(tables/"fixed_content_position_movement.csv",content_rows)
    write_csv(tables/"temporal_dimensions.csv",dimensions)
    write_csv(tables/"representation_cka.csv",cka_rows)
    write_csv(tables/"final_labels.csv",labels)
    atomic_json(tables/"definitions.json",dict(
        independent_unit="problem, not token; paired conditions reuse originals",
        cka_rows="up to 512 fixed problem-position pairs from dense cohort; full width, no projection",
        cka_intervals="rows within problems are correlated; bootstrap problems in subsequent inference",
        dimension="temporal covariance of one fixed position at a fixed readout; rank <= steps-1",
        dimension_floor="zero when centered scatter <= max(1e-12 * uncentered squared norm, 1e-25); raw vectors retained",
        graph="correlation of relative position movement after subtracting each-pass global movement",
        graph_interpretation="observational coordination; attention and causal influence require separate evidence",
        fixed_content="final EOS-based scope is retrospective; collection always uses a fixed generated window",
        precision="full sampled feature vectors retained as float32; projections are auxiliary",
        energy="squared displacement is available; no learned energy or Lyapunov function assumed"))
    print("NUMERICAL_TABLES_WRITTEN",str(tables),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    summarize(parser.parse_args().output)
