"""Replay potentially invalid final programs, caching decoded changes for a CPU checker."""
import json
from pathlib import Path
import sys
import torch
from .budget_eval import split, sigma, Objective, native, load_model
from .heldout import load_split


@torch.no_grad()
def replay(net, trajectory, rows, indices, tok):
    grid=torch.linspace(1,1e-5,65,device='cuda')
    priors=[]
    for i in indices:
        j=i//16*16
        seed=torch.Generator(device='cuda').manual_seed(733+j)
        # Reconstruct the original shape, including the last partial batch.
        xt=torch.randint(net.vocab_embed.matrix.shape[0],(min(16,len(rows)-j),512),
                         device='cuda',generator=seed)
        priors.append(xt[i-j])
    x=torch.stack(priors)
    sizes=torch.tensor([len(rows[i].prefix) for i in indices],device='cuda')
    for j,i in enumerate(indices):
        x[j,:len(rows[i].prefix)]=torch.tensor(rows[i].prefix,device='cuda')
    valid=torch.arange(512,device='cuda')[None]>=sizes[:,None]
    state=trajectory(x,valid,True,None)
    predictions=[]
    for t in range(64):
        lp,state=net.forward_law(state,sigma(grid,t).expand(len(indices)),
              prediction_grad=False,return_carry=t<63,carry_temperature=1.)
        predictions.append(lp.argmax(-1))
        del lp
    for i,steps in zip(indices,torch.stack(predictions,dim=1).tolist()):
        res={}
        for t,ids in enumerate(steps,1):
            code=tok.decode(ids[len(rows[i].prefix):],skip_special_tokens=True)
            res[code]=t
        yield i,sorted([(t,c) for c,t in res.items()],reverse=True)


def main(home,root,arm):
    data=root/'data'
    manifest=json.loads((data/'manifest.json').read_text())
    tok,test=load_split(data,'test')
    pool=split(root,tok,manifest)
    cfg=json.loads((root/'revision10/protocol.json').read_text())
    path=Path(cfg['checkpoint']) if arm=='base' else root/'revision10/best.ckpt'
    net=load_model(path).backbone.eval().requires_grad_(False)
    trajectory=Objective(net,native.LAB).trajectory_type
    dest=root/'budget14v3'
    for kind,rows in [('test',test),('replicate',pool)]:
        original={}
        if kind=='test':
            for f in (home/'heldout-14v2').glob(f'test-*-{arm}.jsonl'):
                for line in f.open():
                    r=json.loads(line)
                    original[r['index']]=r
            assert len(original)==1319
        else:
            for f in dest.glob(arm+'-*.jsonl'):
                for line in f.open():
                    r=json.loads(line)
                    if r['i']>=997:
                        original[r['i']]=r['attempts'][0]
            assert len(original)==3154
        # Replay only failures of the narrower arithmetic checker. The CPU
        # evaluator will verify that these contain all nonnumeric outcomes.
        ids=sorted(i for i,a in original.items() if a['value'] is None)
        print('replaying',kind,len(ids),flush=True)
        with (dest/f'replay-{arm}-{kind}.jsonl').open('x') as out:
            for start in range(0,len(ids),16):
                for i,history in replay(net,trajectory,rows,ids[start:start+16],tok):
                    same=original[i]['code']==history[0][1]
                    out.write(json.dumps(dict(i=i,same=same,gold=rows[i].gold,history=history))+'\n')
                out.flush()
    print('finished',arm)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
