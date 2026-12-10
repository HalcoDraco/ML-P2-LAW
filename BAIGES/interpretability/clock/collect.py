"""Collect, reduce and publish one task; raw activation batches live only on Scratch."""

import argparse
from contextlib import contextmanager
import csv
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

from BAIGES.interpretability import ROOT
from BAIGES.interpretability.runtime import Task, atomic_json, fingerprint
from BAIGES.interpretability.clock.metrics import candidates, comparisons, configs, distances, evaluate_surface, group_split


def json_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


@contextmanager
def locked(path):
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def select_positions(task, rows, protocol):
    positions, lengths = [], []
    for row in rows:
        prefix = len(task.prompt(row)); lengths.append(prefix)
        if task.task == 'math':
            eligible = np.arange(prefix, min(task.length, prefix+protocol['math_output_window']))
        else:
            eligible = prefix+np.flatnonzero(np.asarray(row['grid']) == (0 if task.task == 'sudoku' else 2))
        if len(eligible) < protocol['positions']:
            raise ValueError('Too few input-selected output positions')
        positions.append(eligible[np.linspace(0, len(eligible)-1, protocol['positions']).round().astype(int)])
    return np.stack(positions), np.asarray(lengths)


class Capture:
    def __init__(self, task, positions):
        self.task = task
        self.positions = torch.as_tensor(positions, device=task.device)
        self.current = {}
        self.logits = None
        self.handles = [task.net.blocks[task.middle-1].register_forward_hook(self.hook('middle')),
                        task.net.blocks[-1].register_forward_hook(self.hook('last')),
                        task.net.output_layer.register_forward_hook(self.output)]

    def select(self, tensor):
        return tensor.detach().float().gather(1, self.positions[..., None].expand(-1, -1, self.task.width))

    def hook(self, name):
        def capture(_module, _args, output):
            self.current[name] = self.select(output).cpu().numpy().copy()
        return capture

    def output(self, _module, _args, output):
        self.logits = output.detach()

    def close(self):
        for handle in self.handles:
            handle.remove()


def build_carry(task, logits, initial, lengths, temperature):
    valid = (torch.arange(task.length, device=task.device)[None] >= lengths[:, None]).long()
    return task.net._build_carry(logits, None, initial, carry_representation='expected_embedding',
        temperature=temperature, detach=True, x0=initial, valid_tokens=valid)


@torch.inference_mode()
def collect(task, rows, config, protocol, positions):
    task.temperature = config['temperature']
    task.sampler.temperature_schedule = lambda _: task.temperature
    state, lengths = task.initial(rows, config['steps'], protocol['seed']+config['seed_offset'])
    initial = state.xt.clone()
    mask = torch.arange(task.length, device=task.device)[None] < lengths[:, None]
    prefix_embedding = task.net.vocab_embed.renormalize(task.net.vocab_embed(initial))
    capture = Capture(task, positions)
    features = np.empty((len(rows), config['steps'], 4, protocol['positions'], task.width), np.float32)
    tokens = np.empty((len(rows), config['steps'], task.length), np.int32)
    anchors = []
    started = time.monotonic()
    try:
        for index in range(config['steps']):
            incoming = state.trajectory.carry
            if incoming is None:
                incoming = prefix_embedding
            selected_input = capture.select(incoming).cpu().numpy()
            packet = None
            if config['name'] == 'n64_t1' and index in protocol['anchor_passes']:
                packet = dict(xt=initial.cpu().clone(), carry=incoming.cpu().clone(),
                              prefix=lengths.cpu().clone(), time=float(state.timesteps[index]), pass_index=index)
            task.sampler.step(task.model, state)
            logits = capture.logits
            if state.done:
                outgoing = build_carry(task, logits, initial, lengths, task.temperature)
            else:
                outgoing = state.trajectory.carry
            assert torch.equal(outgoing[mask], prefix_embedding[mask]), 'Prompt projection differs'
            # Preserve the native probability rounding used by the greedy sampler.
            ids = (logits/task.temperature).log_softmax(-1).exp().argmax(-1)
            ids = torch.where(mask, initial, ids)
            if state.done:
                assert torch.equal(ids, state.xt), 'Recorded tokens differ from native final decode'
            tokens[:, index] = ids.cpu().numpy()
            features[:, index] = np.stack([selected_input, capture.current['middle'],
                                           capture.current['last'], capture.select(outgoing).cpu().numpy()], axis=1)
            if packet is not None:
                packet['hidden'] = {key: value.copy() for key, value in capture.current.items()}
                anchors.append(packet)
        return dict(features=features, tokens=tokens, times=state.timesteps[:-1].cpu().numpy(),
                    initial=initial.cpu().numpy(), prefixes=lengths.cpu().numpy()), anchors, time.monotonic()-started
    finally:
        capture.close()


@torch.inference_mode()
def probe(task, anchors, rows, positions, protocol):
    results = []
    capture = Capture(task, positions)
    def forward(packet, clock):
        packet = dict(packet, time=np.full(len(rows), clock))
        logits = task.final_logits(packet)
        return {k: v.copy() for k,v in capture.current.items()}, logits
    try:
        for packet in anchors:
            native_time = packet['time']
            baseline, logits = forward(packet, native_time)
            for name in ['middle','last']:
                assert np.array_equal(baseline[name], packet['hidden'][name]), 'Native replay differs'
            reference_carry = build_carry(task, logits, packet['xt'].to(task.device),
                                          packet['prefix'].to(task.device), 1.)
            selected_reference = capture.select(reference_carry).cpu().numpy()
            for clock in protocol['probe_clocks']:
                hidden, _ = forward(packet, clock)
                for i, row in enumerate(rows):
                    for point in ['middle','last']:
                        a, b = baseline[point][i], hidden[point][i]
                        change = np.linalg.norm(b-a)/max(np.linalg.norm(a),1e-30)
                        results.append(dict(id=row['id'], kind='fixed_carry_clock', point=point,
                            anchor=packet['pass_index']+1, native_time=native_time, clock=clock,
                            temperature=1., relative_change=float(change), replay_error=0.))
            for temperature in protocol['temperatures']:
                task.temperature = temperature
                repeated, raw_logits = forward(packet, native_time)
                for point in ['middle','last']:
                    assert np.array_equal(repeated[point], baseline[point]), 'Temperature entered hidden forward'
                outgoing = build_carry(task, raw_logits, packet['xt'].to(task.device),
                                        packet['prefix'].to(task.device), temperature)
                selected = capture.select(outgoing).cpu().numpy()
                next_packet = dict(packet, carry=outgoing.cpu(), time=max(native_time-1/64,1e-5))
                next_hidden, _ = forward(next_packet, next_packet['time'])
                reference_next = dict(next_packet, carry=reference_carry.cpu())
                next_baseline, _ = forward(reference_next, next_packet['time'])
                for i, row in enumerate(rows):
                    results.append(dict(id=row['id'], kind='fixed_input_temperature', point='hidden',
                        anchor=packet['pass_index']+1, native_time=native_time, clock=native_time,
                        temperature=temperature, relative_change=0., replay_error=0.))
                    change=np.linalg.norm(selected[i]-selected_reference[i])/max(np.linalg.norm(selected_reference[i]),1e-30)
                    results.append(dict(id=row['id'], kind='fixed_logits_temperature', point='outgoing_carry',
                        anchor=packet['pass_index']+1, native_time=native_time, clock=native_time,
                        temperature=temperature, relative_change=float(change), replay_error=0.))
                    for point in ['middle','last']:
                        change=np.linalg.norm(next_hidden[point][i]-next_baseline[point][i])/max(np.linalg.norm(next_baseline[point][i]),1e-30)
                        results.append(dict(id=row['id'], kind='next_pass_temperature', point=point,
                            anchor=packet['pass_index']+1, native_time=native_time, clock=next_packet['time'],
                            temperature=temperature, relative_change=float(change), replay_error=0.))
    finally:
        capture.close()
        task.temperature=1.
    return results


def reduce_batch(task, rows, arrays, positions, protocol, output, global_start):
    all_configs = [c for c in configs(protocol) if c['name'] in arrays]
    scores, clipping, keys, profiles, surfaces, sums, counts = [], [], [], [], {}, {}, {}
    reference=arrays['n64_t1']; candidates_list=candidates(protocol)
    for a, b, family in comparisons(all_configs):
        left, right = arrays[a['name']], arrays[b['name']]
        for i, row in enumerate(rows):
            masks={'tracked':np.ones(protocol['positions'],bool)}
            if task.task=='math':
                final=reference['tokens'][i,-1]
                eos=np.flatnonzero((final==task.eos)&(np.arange(task.length)>=reference['prefixes'][i]))
                masks['baseline_content']=positions[i] <= (eos[0] if len(eos) else task.length-1)
            for scope, keep in masks.items():
                if not keep.any():continue
                for point, name in enumerate(protocol['readouts']):
                    x=np.asarray(left['features'][i,:,point])[:,keep]
                    y=np.asarray(right['features'][i,:,point])[:,keep]
                    for metric, matrix in distances(x,y).items():
                        r=evaluate_surface(matrix,left['times'],right['times'],protocol)
                        same=bool(np.array_equal(left['tokens'][i,-1],right['tokens'][i,-1]))
                        key=dict(id=row['id'],split=row['split'],family=family,a=a['name'],b=b['name'],
                                 point=name,scope=scope,metric=metric,same_final_tokens=same)
                        keys.append(dict(key,oracle=r['oracle'],
                            median_near_width=float(np.median(r['near_high']-r['near_low'])),
                            median_row_contrast=float(np.median(r['row_contrast']))))
                        scores.append(r['costs']);clipping.append(r['clipped'])
                        profiles.append(dict(key,source_time=r['source_time'].tolist(),best_time=r['best_time'].tolist(),
                            near_low=r['near_low'].tolist(),near_high=r['near_high'].tolist(),
                            row_contrast=r['row_contrast'].tolist(),oracle_profile=r['oracle_profile'].tolist()))
                        if global_start+i < protocol['saved_surface_count'] and scope=='tracked':
                            surface_key=f'{i}_{a["name"]}_{b["name"]}_{name}_{metric}'
                            surfaces[surface_key]=matrix.astype(np.float32)
                        if metric=='relative_l2':
                            group=f'{row["split"]}__{a["name"]}__{b["name"]}__{name}__{scope}'
                            grid=np.linspace(max(left['times'].min(),right['times'].min()),1,65)
                            interpolated=np.stack([np.interp(grid,right['times'][::-1],v[::-1]) for v in matrix])
                            interpolated=np.stack([np.interp(grid,left['times'][::-1],v[::-1]) for v in interpolated.T]).T
                            sums[group]=sums.get(group,0)+interpolated
                            counts[group]=counts.get(group,0)+1
    atomic_json(output/'keys.json',keys)
    np.savez_compressed(output/'costs.npz',costs=np.asarray(scores),clipped=np.asarray(clipping))
    with gzip.open(output/'profiles.jsonl.gz','wt') as stream:
        for row in profiles:stream.write(json.dumps(row)+'\n')
    if surfaces:np.savez_compressed(output/'example_surfaces.npz',**surfaces)
    np.savez_compressed(output/'surface_sums.npz',**sums)
    atomic_json(output/'surface_counts.json',counts)
    # Per-problem surfaces are reduced at once; retain their sum for population plots.
    return len(scores)


def run(args):
    protocol=json.loads(Path(args.protocol).read_text())
    rows=json_rows(args.cases)[:protocol['count_per_task']]
    assert len(rows)==protocol['count_per_task']
    for row in rows:row['split']=group_split(row,protocol['split_seed'])
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    scratch=Path(args.scratch);scratch.mkdir(parents=True,exist_ok=True)
    if scratch.resolve() == output.resolve():
        raise ValueError('Scratch and compact output directories must differ')
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required for this collection')
    task=Task(args.task,'cuda',args.checkpoint,1.)
    frozen=dict(protocol,task=args.task,checkpoint_sha256=task.checkpoint_hash,cases_sha256=fingerprint(args.cases),
                code={p.name:fingerprint(p) for p in Path(__file__).parent.glob('*.py')},
                torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(0))
    manifest=output/'protocol.json'
    if manifest.exists() and json.loads(manifest.read_text())!=frozen:raise RuntimeError('Protocol changed')
    atomic_json(manifest,frozen)
    atomic_json(output/'cohort.json',rows)
    began=time.time()
    with locked(output/'worker.lock'):
        for start in range(0,len(rows),args.batch_size):
            batch=rows[start:start+args.batch_size]
            target=output/f'batch_{start:06d}'
            if (target/'complete.json').exists():
                for file,info in json.loads((target/'complete.json').read_text())['files'].items():
                    if fingerprint(target/file)!=info['sha256']:raise RuntimeError('Corrupt completed batch')
                continue
            raw=scratch/f'batch_{start:06d}';raw.mkdir(exist_ok=True)
            partial=output/f'batch_{start:06d}.partial'
            if partial.exists():shutil.rmtree(partial)
            partial.mkdir()
            positions,lengths=select_positions(task,batch,protocol)
            arrays={};metadata=[];probes=[]; prior=None
            started=time.monotonic()
            for config in configs(protocol):
                if config['seed_offset'] and start>=protocol['seed_control_count']:continue
                path=raw/(config['name']+'.npz')
                features=raw/(config['name']+'.npy')
                # A raw batch is replayed after interruption; only published batches are resumed.
                result,anchors,seconds=collect(task,batch,config,protocol,positions)
                if not config['seed_offset']:
                    if prior is not None:assert np.array_equal(prior,result['initial'])
                    prior=result['initial'].copy()
                np.save(features,result.pop('features'))
                np.savez_compressed(path,**result)
                result['features']=np.load(features,mmap_mode='r')
                arrays[config['name']]=result
                for i,row in enumerate(batch):
                    score=task.evaluate(torch.from_numpy(result['tokens'][i,-1]),row,int(lengths[i]))
                    metadata.append(dict(id=row['id'],split=row['split'],config=config['name'],final=score,seconds=seconds/len(batch)))
                if start<protocol['probe_count'] and anchors:
                    probes.extend(probe(task,anchors,batch,positions,protocol))
                print(json.dumps(dict(event='trajectory_batch',task=args.task,start=start,config=config['name'],seconds=round(seconds,2))),flush=True)
            np.savez_compressed(partial/'trajectories.npz',positions=positions,prefixes=lengths,
                **{f'{name}_tokens':a['tokens'] for name,a in arrays.items()},
                **{f'{name}_times':a['times'] for name,a in arrays.items()})
            atomic_json(partial/'outcomes.json',metadata)
            atomic_json(partial/'probes.json',probes)
            reduce_batch(task,batch,arrays,positions,protocol,partial,start)
            del arrays
            files={p.name:dict(bytes=p.stat().st_size,sha256=fingerprint(p)) for p in partial.iterdir() if p.is_file()}
            atomic_json(partial/'complete.json',dict(count=len(batch),seconds=time.monotonic()-started,files=files))
            partial.replace(target)
            # Retain raw Scratch batches until the user has reviewed the conclusions.
            assert all(fingerprint(target/name)==info['sha256'] for name,info in files.items())
            assert raw.parent==scratch and raw.name.startswith('batch_') and not raw.is_symlink()
            atomic_json(output/'status.json',dict(state='running',completed=start+len(batch),total=len(rows),
                elapsed_hours=(time.time()-began)/3600,updated_unix=time.time()))
            print('BATCH_PUBLISHED_RAW_RETAINED',start+len(batch),flush=True)
        from BAIGES.interpretability.clock.summarize import summarize
        summarize(output,protocol)
        atomic_json(output/'status.json',dict(state='complete',completed=len(rows),total=len(rows),
            elapsed_hours=(time.time()-began)/3600,updated_unix=time.time()))
        from BAIGES.interpretability.clock.cross_models import maybe_summarize
        maybe_summarize(output.parent,protocol)
        print('ALIGNMENT_COMPLETED',args.task,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ['task','checkpoint','cases','output','scratch','protocol']:parser.add_argument('--'+arg,required=True)
    parser.add_argument('--batch-size',type=int,default=4)
    run(parser.parse_args())
