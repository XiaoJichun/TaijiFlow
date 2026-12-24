"""Condition recall on the frozen model's confidence before observing the next token."""
from taijiflow.config import cfg
import argparse
import csv
import json
from pathlib import Path
import torch
from taijiflow.lm.continual.continual_lm import datasets,BOOKS
from taijiflow.lm.models.checkpoints import load_model
from tools.lm.evaluation.recall_eval import features,distribution,mix,bpc
from taijiflow.lm.memory.recall_cache import LENGTHS,PATH,LIMIT

TRUST = PATH.with_name('trust_weights.json')


def inputs(model,data):
    probs = distribution(model,data)
    peak = probs.amax(1)
    target = probs.gather(1,data[1:,None]).flatten()
    return target,peak


def apply(p,peak,feats,w):
    # One shared coefficient across lengths shifts every gate logit.
    count,mode,hits = feats
    n = count.clamp_min(1)
    bias,freq,confidence = w[:-1].reshape(-1,3).unbind(1)
    logits = bias+freq*n.log()+confidence*(mode/n-1)+w[-1]*(peak[:,None]-.5)
    gates = logits.sigmoid()*(count>0)
    for i in range(len(LENGTHS)):
        p = torch.lerp(p,hits[:,i]/n[:,i],gates[:,i])
    return p


def train(p,peak,feats):
    w = torch.zeros(len(LENGTHS)*3+1,dtype=torch.float64,requires_grad=True)
    opt = torch.optim.Adam([w],lr=.08)
    rng = torch.Generator().manual_seed(937)
    for _ in range(400):
        idx = torch.randint(len(p),(2048,),generator=rng)
        pred = apply(p[idx],peak[idx],tuple(x[idx] for x in feats),w)
        loss = -pred.log().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return w.detach()


def guarded(p,feats,weights):
    count,mode,_ = feats
    n = count.clamp_min(1)
    bias,freq,confidence = weights.unbind(1)
    logits = bias+freq*n.log()+confidence*(mode/n-1)
    mass = 1-(1-logits.sigmoid()*(count>0)).prod(1)
    q = mix(p,feats,weights)
    return torch.lerp(p,q,.5/mass.clamp_min(.5))


def metrics(p,q):
    damage = (p.log2()-q.log2()).clamp_min(0)
    return [bpc(q),damage.mean().item(),(damage>1+1e-10).double().mean().item()]


def run(text,archive,folder):
    torch.set_num_threads(cfg.experiment.threads)
    chars,sets = datasets(text,archive)
    def load(kind,seed):
        model,alphabet = load_model(folder/f'{kind}-{seed}.pt')
        assert chars==alphabet
        return model
    old = torch.tensor(json.loads(PATH.read_text()),dtype=torch.float64)
    val = sets[0][1][:53249]
    p,peak = inputs(load('wide_localpair',0),val)
    feats = features(val,LIMIT)
    w = train(p,peak,feats)
    TRUST.write_text(json.dumps(w.tolist(),indent=2)+'\n')
    for mask in (peak<.5,peak>=.5,peak>=0):
        print('validation',int(mask.sum()),float(w[-1]),metrics(p[mask],mix(p,feats,old)[mask]),
              metrics(p[mask],apply(p,peak,feats,w)[mask]),flush=True)
    with open('trust_results.csv','w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('book,model,seed,limit,old_bpc,old_damage,old_tail,new_bpc,new_damage,new_tail,safe_bpc,safe_damage,safe_tail'.split(','))
        for book,(_,_,test) in zip(BOOKS,sets):
            data = test[:53249]
            stats = {n:features(data,n) for n in (2048,LIMIT)}
            for kind in ('wide_localpair','wide','mamba','transformer'):
                for seed in range(3):
                    p,peak = inputs(load(kind,seed),data)
                    for n,feats in stats.items():
                        m = metrics(p,mix(p,feats,old))+metrics(p,apply(p,peak,feats,w))
                        m += metrics(p,guarded(p,feats,old))
                        out.writerow([book,kind,seed,n,*[round(x,8) for x in m]])
            print(book,flush=True)
            f.flush()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('text',type=Path)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--folder',type=Path,default=Path(cfg.experiment.folders.training))
    args = parser.parse_args()
    run(args.text,args.archive,args.folder)
