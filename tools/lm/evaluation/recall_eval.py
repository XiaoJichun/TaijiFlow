"""Calibrate on Shakespeare validation. Reuse unchanged gates on all test streams."""
from taijiflow.config import cfg
import argparse
import csv
import json
from pathlib import Path
import torch
from taijiflow.lm.continual.continual_lm import BOOKS,datasets
from taijiflow.lm.models.checkpoints import load_model
from taijiflow.lm.memory.streaming import Stream
from taijiflow.lm.memory.recall_cache import LENGTHS,LIMIT,PATH,SharedHistory


def features(data,limit):
    cache = SharedHistory(LENGTHS,limit)
    rows = []
    ids = data.tolist()
    for token,target in zip(ids,ids[1:]):
        rows.append([(sum(c.values()),max(c.values(),default=0),c.get(target,0))
                     for c in cache.read(token)])
    return torch.tensor(rows,dtype=torch.float64).unbind(-1)


@torch.no_grad()
def distribution(model,data):
    runner = Stream(model,half_life=32,window=32)
    logits = []
    for doc in data[:-1].split(4096):
        runner.reset()
        logits.extend(runner(x[None])[0] for x in doc.split(128))
    return torch.cat(logits).double().softmax(-1)


def base(model,data):
    return distribution(model,data).gather(1,data[1:,None]).flatten()


def mix(p,features,weights=None,orders=len(LENGTHS),fixed=(4,.5)):
    count,peak,hits = features
    n = count.clamp_min(1)
    if weights is None:
        strength,w = fixed
        gate = w*count/(strength+count)
    else:
        bias,freq,confidence = weights.unbind(1)
        gate = (bias+freq*n.log()+confidence*(peak/n-1)).sigmoid()*(count>0)
    for i in range(orders):
        p = torch.lerp(p,hits[:,i]/n[:,i],gate[:,i])
    return p


def bpc(p):
    return -p.log2().mean().item()


def fit(p,features):
    weights = torch.zeros(len(LENGTHS),3,dtype=torch.float64,requires_grad=True)
    opt = torch.optim.Adam([weights],lr=.08)
    rng = torch.Generator().manual_seed(937)
    for _ in range(400):
        idx = torch.randint(len(p),(2048,),generator=rng)
        prob = mix(p[idx],tuple(x[idx] for x in features),weights)
        loss = -prob.log().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return weights.detach()


def run(text,archive,folder):
    torch.set_num_threads(cfg.experiment.threads)
    chars,sets = datasets(text,archive)
    def load(kind,seed):
        model,alphabet = load_model(folder/f'{kind}-{seed}.pt')
        assert chars==alphabet
        return model
    val = sets[0][1][:53249]
    p = base(load('wide_localpair',0),val)
    feats = features(val,LIMIT)
    w = fit(p,feats)
    fixed = min(((s,a) for s in (1,2,4,8,16,32) for a in (.25,.5,.75,1)),
                key=lambda pair:bpc(mix(p,feats,fixed=pair)))
    print('validation',fixed,bpc(p),bpc(mix(p,feats,fixed=fixed)),bpc(mix(p,feats,w)),flush=True)
    PATH.write_text(json.dumps(w.tolist(),indent=2)+'\n')
    with open('recall_results.csv','w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('book,model,seed,base,original,fixed_long,learned_short,learned_long,improved,worse'.split(','))
        for book,(_,_,test) in zip(BOOKS,sets):
            data = test[:53249]
            short = features(data,2048)
            long = features(data,LIMIT)
            for kind in ('wide_localpair','wide','mamba','transformer'):
                for seed in range(3):
                    p = base(load(kind,seed),data)
                    q = mix(p,long,w)
                    versions = (p,mix(p,short,orders=4),mix(p,long,fixed=fixed),mix(p,short,w),q)
                    row = [book,kind,seed,*[round(bpc(v),6) for v in versions],
                           int((q>p).sum()),int((q<p).sum())]
                    out.writerow(row)
                    if seed==0:
                        print(row,flush=True)
            f.flush()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('text',type=Path)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--folder',type=Path,default=Path(cfg.experiment.folders.training))
    args = parser.parse_args()
    run(args.text,args.archive,args.folder)
