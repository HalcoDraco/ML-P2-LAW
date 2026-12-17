"""Fixed-budget replication. Generate candidates without reading gold during inference."""
import argparse
from pathlib import Path
import json
import sys
import time
import hashlib
import numpy as np
import torch

from revisions import questions, sigma
from teacher import number
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'math_training'))
from train import native, Objective, load_model


def split(root, tok, manifest):
    data = root / 'data'
    train, dev = questions(data/'gsm8k_train.jsonl', tok, manifest, 256, data/'gsm8k_dev.jsonl')
    _, confirm = questions(data/'gsm8k_train.jsonl', tok, manifest, 741, data/'gsm8k_confirm.jsonl')
    used = set()
    for arm, step in [('05',450), ('10',200), ('25',250)]:
        run = root / ('revision'+arm)
        cfg = json.loads((run/'protocol.json').read_text())
        assert (cfg['batch'], cfg['seed']) == (64,433)
        history = [json.loads(x) for x in (run/'history.jsonl').read_text().splitlines()]
        for event in history:
            if event['event'] == 'revision' and event['step'] <= step:
                rng = np.random.default_rng(cfg['seed'] + (event['step']-1)*100003)
                used.update(rng.choice(len(train),cfg['batch'],replace=False).tolist())
    held = [q for i,q in enumerate(train) if i not in used]
    assert (len(dev),len(confirm),len(train),len(held)) == (256,741,6476,3154)
    rows = dev + confirm + held
    assert len({' '.join(q.text.lower().split()) for q in rows}) == len(rows)
    return rows


@torch.no_grad()
def predict(net, trajectory, rows, tok, grid, seed, specials):
    device = grid.device
    xt = torch.randint(net.vocab_embed.matrix.shape[0], (len(rows),512), device=device,
                       generator=torch.Generator(device=device).manual_seed(seed))
    lengths = torch.tensor([len(q.prefix) for q in rows], device=device)
    for i,q in enumerate(rows):
        xt[i,:len(q.prefix)] = torch.tensor(q.prefix, device=device)
    valid = torch.arange(512,device=device)[None] >= lengths[:,None]
    state = trajectory(xt,valid,True,None)
    n = len(grid)-1
    for step in range(n):
        p,state = net.forward_law(state,sigma(grid,step).expand(len(rows)),
                                  prediction_grad=False,return_carry=step<n-1,carry_temperature=1.)
        if step == n-3:
            early = p.argmax(-1)
        if step == n-1:
            logp, tokens = p.max(-1)
        del p
    tokens, logp, early = tokens.tolist(), logp.tolist(), early.tolist()
    for i,q in enumerate(rows):
        j = len(q.prefix)
        code = tok.decode(tokens[i][j:], skip_special_tokens=True)
        slots = [k for k in range(j,512) if tokens[i][k] not in specials]
        scores = sorted(-logp[i][k] for k in slots)
        length = max(1,len(slots))
        features = [len(slots),sum(scores)/length,max(scores,default=0),
                    sum(scores[-5:])/min(5,length),
                    sum(early[i][k]!=tokens[i][k] for k in slots)/length]
        yield dict(code=code,value=number(code),features=features)


def main(root, out, shard):
    cfg = json.loads((root/'revision10/protocol.json').read_text())
    data = root/'data'
    manifest = json.loads((data/'manifest.json').read_text())
    tok = native.Tokenizer.from_file(str(data/'tokenizer.json'))
    rows = split(root,tok,manifest)
    out.mkdir(parents=True,exist_ok=True)
    print('ready',len(rows),shard)
    grids = {n:torch.linspace(1,1e-5,n+1,device='cuda') for n in [16,64]}
    for arm,path in [('base',Path(cfg['checkpoint'])),('10',root/'revision10/best.ckpt')]:
        with path.open('rb') as f:
            sha = hashlib.file_digest(f,'sha256').hexdigest()
        assert sha == (cfg[str(path.resolve())] if arm=='base' else
                       '94c283ae746674e9f3c891a9bee9b17e8d110995c08821e4bf302e1a7d8db900')
        net = load_model(path).backbone.eval().requires_grad_(False)
        trajectory = Objective(net,native.LAB).trajectory_type
        start = time.monotonic()
        with (out/f'{arm}-{shard}.jsonl').open('x') as f:
            for b,i in enumerate(range(shard*16,len(rows),48)):
                batch=rows[i:i+16]
                attempts = [list(predict(net,trajectory,batch,tok,grids[n],733+i+100003*k,
                                         {manifest['pad'],manifest['eos']}))
                            for n,k in [(64,0),(16,0),(16,1),(16,2),(16,3)]]
                for j, group in enumerate(zip(*attempts,strict=True),i):
                    key=hashlib.sha256(rows[j].text.encode()).hexdigest()
                    f.write(json.dumps(dict(i=j,key=key,gold=rows[j].gold,attempts=group))+'\n')
                f.flush()
                if b%5==0:
                    print(arm,b+1,round(time.monotonic()-start,1),flush=True)
        del net
    print('complete',shard)


if __name__ == '__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
