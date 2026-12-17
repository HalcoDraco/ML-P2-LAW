"""Fit a paired selector on old development data. Freeze before scoring the new split."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from law_refinement.paths import OUTPUTS

from .paired_gsm import compare

NAMES = ['length','mean_surprisal','max_surprisal','worst_five','late_change','agreement']
ARMS = ['base','10']


def read(root, arm, split):
    rows = {}
    keys = {}
    with gzip.open(root / f'{arm}-{split}.gz', 'rt') as file:
        for line in file:
            i, key, k, value, hit, strict, status, *features = json.loads(line)
            assert (i,k) not in rows and key == keys.setdefault(i,key)
            rows[i,k] = value, hit, strict, features
    ids = range(997) if split == 'fit' else range(997,4151)
    assert len(rows) == 5*len(ids) and len(set(keys.values())) == len(ids)
    vals, hits, strict, feats = zip(*(rows[i,k] for i in ids for k in range(5)), strict=True)
    values = np.array(vals,dtype=float).reshape(-1,5)[:,1:]
    valid = np.isfinite(values)
    votes = np.isclose(values[:,:,None],values[:,None,:],atol=1e-6,rtol=0).sum(-1)
    x = np.array(feats).reshape(len(ids),5,5)[:,1:]
    x = np.concatenate([x,np.expand_dims(votes,-1)],axis=-1)
    assert np.isfinite(x).all()
    missing = np.isnan(np.array(vals,dtype=float).reshape(-1,5)[:,0])
    return (x, valid, np.reshape(hits,(-1,5)), np.reshape(strict,(-1,5)),
            missing, [keys[i] for i in ids])


def fit(x,valid,hits):
    # Compare each correct attempt with every incorrect numeric alternative on the same prompt.
    y = hits[:,1:].astype(bool)
    i,j,k = np.where((y & valid)[:,:,None] & (~y & valid)[:,None,:])
    d = x[i,j] - x[i,k]
    data = np.vstack([d,-d])
    scale = StandardScaler(with_mean=False).fit(data)
    clf = LogisticRegression(C=0.1,fit_intercept=False,max_iter=1000)
    clf.fit(scale.transform(data),np.repeat([1,0],len(d)))
    return dict(weights=(clf.coef_[0]/scale.scale_).tolist(),pairs=len(d),questions=len(set(i)))


def outcomes(arrays, weights):
    x,valid,hits,strict,_,_ = arrays
    def pick(scores):
        index = np.where(valid,scores,-np.inf).argmax(1)
        return hits[np.arange(len(x)),index+1]
    return dict(single=hits[:,0], strict=strict[:,0], first=hits[:,1],
                vote=pick(x[:,:,-1]), ranked=pick(x@np.asarray(weights)),
                any_correct=hits[:,1:].max(1))


def holm(ps):
    order = np.argsort(ps)
    adjusted = np.empty(len(ps))
    adjusted[order] = np.minimum(1,np.maximum.accumulate(np.array(ps)[order]*np.arange(len(ps),0,-1)))
    return adjusted


def interaction(data,output):
    """Exploratory paired comparison. Keep all four seeds of each question together."""
    diff=data['10'][2]-data['base'][2]
    short=diff[:,1:].mean(1)
    rng=np.random.default_rng(433)
    with (output/'gsm_budget_interaction.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['contrast','delta_pp','lower_pp','upper_pp'])
        for label,x in [('short',short),('long_minus_short',diff[:,0]-short)]:
            values,counts=np.unique(x,return_counts=True)
            sims=rng.multinomial(len(x),counts/len(x),size=100000)@values/len(x)
            w.writerow([label,x.mean()*100,*np.percentile(sims,[2.5,97.5])*100])
    with (output/'gsm_budget_breakdown.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['arm','passes','attempts','numeric','hits','all_attempts_invalid'])
        for arm,(x,valid,hits,strict,missing,keys) in data.items():
            w.writerow([arm,16,valid.size,valid.sum(),hits[:,1:].sum(),(~valid.any(1)).sum()])
            w.writerow([arm,64,len(keys),(~missing).sum(),hits[:,0].sum(),missing.sum()])


def add_fallback(root, answers, data):
    """A nonnumeric final program may use only the latest executable predecessor."""
    with gzip.open(root/'fallback.gz','rt') as stream:
        flags = list(csv.reader(stream))
    with gzip.open(root/'audit.gz','rt') as stream:
        audit = list(csv.reader(stream))
    for arm in ARMS:
        for kind in ('test','replicate'):
            idx = 0 if kind=='test' else 997
            rows = [(int(i)-idx,int(same),int(t),ok) for s,a,i,same,t,ok in flags
                    if a==arm and s==kind]
            if kind=='test':
                original = dict((int(i),ok) for s,a,i,_,ok,_ in audit if s==kind and a==arm)
                labels = [original[i] for i in range(1319)]
            else:
                assert sorted(i for i,*_ in rows)==np.flatnonzero(data[arm][-2]).tolist()
                labels = answers[arm+'_single'].copy()
            for i,same,t,ok in rows:
                assert labels[i]=='0' and (ok=='0' or same and 0<t<64)
                labels[i]=ok
            print(kind,arm,'invalid',len(rows),'matched',sum(r[1] for r in rows),
                  'restored',sum(r[2]>0 for r in rows),'gained',sum(int(r[3]) for r in rows))
            if kind=='replicate':
                answers[arm+'_fallback']=labels


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('stage',choices=['fit','replicate'])
    args=parser.parse_args()
    output=OUTPUTS/'training'/'post_training'  # the shipped copies are in results/training/post_training/
    output.mkdir(parents=True, exist_ok=True)
    model=output/'gsm_ranker.json'
    data={arm:read(args.data,arm,args.stage) for arm in ARMS}
    keys=data['base'][-1]
    assert keys == data['10'][-1]
    if args.stage == 'fit':
        trained={arm:fit(*data[arm][:3]) for arm in ARMS}
        print(trained)
        with model.open('x') as f:
            json.dump(dict(features=NAMES,**trained),f,indent=2)
        return
    assert not set(keys).intersection(read(args.data,'base','fit')[-1])
    cfg=json.loads(model.read_text())
    assert cfg['features']==NAMES
    interaction(data,output)
    answers={}
    for arm in ARMS:
        scores=outcomes(data[arm],cfg[arm]['weights'])
        for name,hits in scores.items():
            answers[arm+'_'+name]=[str(v) for v in hits]
            print(arm,name,hits.sum(),round(hits.mean()*100,3))
    add_fallback(args.data,answers,data)
    with (output/'gsm_replication_pairs.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id',*answers])
        w.writerows(zip(range(len(keys)),*answers.values(),strict=True))
    contrasts=[]
    for ref, cand in [('base_single','10_single'),('base_single','10_ranked'),('base_ranked','10_ranked'),
                      ('base_single','base_fallback'),('10_single','10_fallback'),('base_fallback','10_fallback')]:
        row=compare(answers[ref],answers[cand])
        del row['base_no_number'], row['no_number']
        contrasts.append(dict(reference=ref,candidate=cand,**row))
    for r,p in zip(contrasts,holm([r['p_exact'] for r in contrasts])):
        r['p_holm']=float(p)
        print(r)
    with (output/'gsm_replication.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=contrasts[0])
        w.writeheader()
        w.writerows(contrasts)


if __name__=='__main__':
    main()
