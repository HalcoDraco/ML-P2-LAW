"""Collect natural LAW dynamics atomically, with paired budget and seed controls."""

import argparse
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from BAIGES.interpretability.runtime import Task, atomic_json, fingerprint
from BAIGES.interpretability.geometry.datasets import prepare_cases
from BAIGES.interpretability.geometry.measure import Recorder, SCALARS

PROBABILITY_COLUMNS = ["entropy", "effective_candidates", "pmax", "vertex_distance",
                       "argmax_changed", "eos_here", "native_probability_mass"]


@contextmanager
def exclusive(path):
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@torch.inference_mode()
def trajectory(task, rows, steps, seed, dense=False, raw=False):
    state,lengths = task.initial(rows,steps,seed)
    initial = state.xt.clone()
    prefix_mask = torch.arange(task.length,device=lengths.device)[None] < lengths[:,None]
    recorder = Recorder(task.net,lengths,dense,raw,steps)
    tokens, probabilities, times = [],[],[]
    started = time.monotonic()
    try:
        for step in range(steps):
            times.append(float(state.timesteps[step]))
            task.sampler.step(task.model,state)
            logits = recorder.logits
            scaled = logits if task.temperature == 1 else logits / task.temperature
            # These are the exact native softmax coefficients used by _build_carry.
            native = scaled.softmax(-1).float()
            mass = native.sum(-1,keepdim=True)
            p = native / mass.clamp_min(1.e-30)
            ids = scaled.log_softmax(-1).exp().argmax(-1)
            ids = torch.where(prefix_mask,initial,ids)
            entropy = -(p*p.clamp_min(1.e-30).log()).sum(-1)
            effective = 1 / p.square().sum(-1).clamp_min(1.e-30)
            maximum = p.amax(-1)
            if state.done:
                outgoing = task.net._build_carry(logits,None,initial,
                    carry_representation="expected_embedding",temperature=task.temperature,
                    detach=True,x0=initial,valid_tokens=state.trajectory.valid_tokens
                    if state.trajectory is not None else (torch.arange(task.length,device=lengths.device)[None]>=lengths[:,None]).long())
            else:
                outgoing = state.trajectory.carry
            # Prefix projection must hold in the actual outgoing state on every pass.
            expected = task.net.vocab_embed.renormalize(task.net.vocab_embed(initial))
            if not torch.equal(outgoing[prefix_mask],expected[prefix_mask]):
                raise RuntimeError("Clean prompt projection changed")
            vertex = task.net.vocab_embed.renormalize(task.net.vocab_embed(native.argmax(-1)))
            vertex_distance = (outgoing-vertex).norm(dim=-1) / outgoing.norm(dim=-1).clamp_min(1.e-12)
            changed = torch.full(ids.shape,float("nan"),device=ids.device) if not tokens else (ids != tokens[-1]).float()
            eos = torch.zeros_like(maximum) if task.eos is None else (ids == task.eos).float()
            probabilities.append(torch.stack([entropy,effective,maximum,vertex_distance,
                                               changed,eos,mass[...,0]],-1))
            tokens.append(ids.clone())
            recorder.finish_step(outgoing)
            del native,p,logits,scaled
        result = recorder.arrays()
        result.update(tokens=torch.stack(tokens,1).cpu().numpy().astype(np.int32),
                      probability_metrics=torch.stack(probabilities,1).cpu().numpy(),
                      times=np.asarray(times,dtype=np.float32),
                      prefix_lengths=lengths.cpu().numpy(), initial_tokens=initial.cpu().numpy())
        final = tokens[-1].cpu()
        scores = [task.evaluate(final[i],row,int(lengths[i])) for i,row in enumerate(rows)]
        return result,scores,time.monotonic()-started
    finally:
        recorder.close()


def write_batch(path,arrays,rows,scores,seconds):
    temporary = path.with_name(path.name+".partial")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    # Dense tensors are mmap-friendly. Compact measurements compress well on settled passes.
    dense_keys = ["projected","features","layer_features","full_states"]
    for key in dense_keys:
        if key in arrays:
            np.save(temporary/(key+".npy"),arrays.pop(key))
    np.savez_compressed(temporary/"measurements.npz",**arrays)
    atomic_json(temporary/"records.json",[
        dict(row,final=score) for row,score in zip(rows,scores)])
    files = {str(p.relative_to(temporary)):dict(bytes=p.stat().st_size,sha256=fingerprint(p))
             for p in temporary.iterdir() if p.is_file()}
    atomic_json(temporary/"complete.json",dict(count=len(rows),seconds=seconds,files=files))
    temporary.replace(path)


def run_condition(task,rows,output,steps,seed,batch_size,dense_count,raw_count,condition):
    root = output/condition
    root.mkdir(exist_ok=True)
    count = 0
    for start in range(0,len(rows),batch_size):
        # Keep recording levels homogeneous within a batch.
        end = min(start+batch_size,len(rows))
        for boundary in (dense_count,):
            if start < boundary < end:
                raise ValueError("Recording boundaries must be divisible by batch size")
        current=rows[start:end]
        path=root/f"batch_{start:06d}"
        if path.exists():
            complete=json.loads((path/"complete.json").read_text())
            saved=json.loads((path/"records.json").read_text())
            if [r["id"] for r in saved] != [r["id"] for r in current]:
                raise RuntimeError("Resume cohort mismatch")
            for name,info in complete["files"].items():
                if fingerprint(path/name) != info["sha256"]:
                    raise RuntimeError("Resume file checksum mismatch")
        else:
            arrays,scores,seconds=trajectory(task,current,steps,seed,
                dense=start<dense_count,raw=max(0,min(raw_count-start,len(current))))
            write_batch(path,arrays,current,scores,seconds)
            print(json.dumps(dict(event="batch",condition=condition,completed=end,
                                  total=len(rows),seconds=round(seconds,3))),flush=True)
        count=end
        atomic_json(output/"status.json",dict(condition=condition,completed=count,
            total=len(rows),updated_unix=time.time(),state="running"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task",choices=["math","sudoku","maze"],required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--maze-source",type=Path)
    parser.add_argument("--count",type=int,required=True)
    parser.add_argument("--steps",type=int,required=True)
    parser.add_argument("--batch-size",type=int,default=4)
    parser.add_argument("--dense-count",type=int,default=128)
    parser.add_argument("--raw-count",type=int,default=4)
    parser.add_argument("--paired-count",type=int,default=256)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--seed",type=int,default=202612010)
    parser.add_argument("--temperature",type=float,default=1.)
    parser.add_argument("--device",default="cuda")
    args=parser.parse_args()
    if min(args.count,args.steps,args.batch_size) < 1 or args.temperature <= 0:
        parser.error("Counts, steps, batch size and temperature must be positive")
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32=False
    task=Task(args.task,args.device,args.checkpoint,args.temperature)
    protocol=dict(schema=1,task=args.task,count=args.count,steps=args.steps,
        batch_size=args.batch_size,temperature=args.temperature,decoder="argmax",
        seed=args.seed,dense_count=min(args.dense_count,args.count),
        raw_count=min(args.raw_count,args.count),paired_count=min(args.paired_count,args.count),
        points=["input"]+[f"block_{i+1:02d}" for i in range(len(task.net.blocks))]+["outgoing_carry"],
        readouts=[0,len(task.net.blocks)//2,len(task.net.blocks),len(task.net.blocks)+1],
        scalar_columns=SCALARS,probability_columns=PROBABILITY_COLUMNS,
        checkpoint_sha256=task.checkpoint_hash,torch=torch.__version__,
        cuda=torch.version.cuda,hidden_width=task.width,vocabulary=task.model.vocab_size,eos_token=task.eos,
        first_displacement="undefined (NaN)",position_scope="fixed generated positions; no EOS-dependent mask",
        analysis_mask="final first-EOS content mask is retrospective and fixed across passes",
        probability_definition="native softmax coefficients renormalized to unit mass for summaries; mass retained",
        projection="fixed seeded orthogonal projection scaled by sqrt(width/32); approximation only",
        geometry_uses="position vectors; no task rules, labels or spatial adjacency",
        paired_conditions="same input and prior at twice the steps; same input with independent prior at baseline steps",
        inference_precision="frozen FP32 EMA weights; original block-internal autocast; no outer autocast",
        source_hashes={p.name:fingerprint(p) for p in Path(__file__).parent.glob("*.py")})
    with exclusive(args.output/"worker.lock"):
        manifest=args.output/"protocol.json"
        if manifest.exists() and json.loads(manifest.read_text()) != protocol:
            raise RuntimeError("Refusing to resume a different protocol or source version")
        atomic_json(manifest,protocol)
        rows=prepare_cases(task,args.count,args.output,args.seed,args.workers,args.maze_source)
        for name,subset,steps,seed in [
            ("baseline",rows,args.steps,args.seed),
            ("double_budget",rows[:protocol["paired_count"]],args.steps*2,args.seed),
            ("independent_prior",rows[:protocol["paired_count"]],args.steps,args.seed+100000000),
        ]:
            run_condition(task,subset,args.output,steps,seed,args.batch_size,
                          protocol["dense_count"],protocol["raw_count"] if name == "baseline" else 0,name)
        atomic_json(args.output/"status.json",dict(state="collection_complete",updated_unix=time.time()))
        from BAIGES.interpretability.geometry.summarize import summarize
        summarize(args.output)
        atomic_json(args.output/"status.json",dict(state="complete",updated_unix=time.time()))
        print("DYNAMICS_COMPLETED",args.task,flush=True)


if __name__=="__main__":
    main()
