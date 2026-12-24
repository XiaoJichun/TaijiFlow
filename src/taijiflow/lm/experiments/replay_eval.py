"""Calibrate suffix trust by longest match on source validation only."""
from taijiflow.config import cfg
import argparse
import csv
from pathlib import Path
import torch
from taijiflow.lm.experiments.long_eval import evidence,blend,bpc
from taijiflow.lm.experiments.larger_eval import windows
from taijiflow.lm.experiments.million_eval import texts,predict,make,fuse_decay,LENGTH
from taijiflow.lm.continual.replay_train import KINDS,ARMS,UPDATES
from taijiflow.lm.data import corpus

HISTORY = LENGTH*3
GRID = cfg.experiment.replay_grid


def groups(x,events):
    # Evidence weight equals matched length minus two. Cap at six characters.
    rows,_,weight = events
    longest = torch.zeros(x.numel()).scatter_reduce_(0,rows,weight,reduce='amax')
    return longest.long().clamp_max(4).view_as(x)


def calibrate(p,x,y):
    events = evidence(x)
    bucket = groups(x,events)
    losses = torch.stack([-blend(p,events,s).gather(-1,y[...,None]).squeeze(-1).log2()
                          for s in GRID])
    def best(mask):
        return GRID[losses[:,mask].sum(1).argmin().item()]
    fixed = best(bucket>0)
    return fixed,[fixed]+[best(bucket==i) if (bucket==i).any() else fixed for i in range(1,5)]


def read(p,x,levels,events):
    strength = p.new_tensor(levels)[groups(x,events)]
    # Divide all votes for a position by its prior mass.
    rows,values,weight = events
    return blend(p,(rows,values,weight/strength.flatten()[rows]),1.)


def batch(net,data):
    x,y = windows(data,HISTORY)
    p = predict(net,x.reshape(-1,LENGTH)).reshape(*x.shape,-1)
    return p,x,y


@torch.inference_mode()
def evaluate(path,archive,folder,kind,seed,arm):
    torch.set_num_threads(cfg.experiment.threads)
    chars,_,val,test = corpus(path)
    saved = torch.load(folder/f'{kind}-{seed}-{arm}.pt',weights_only=True)
    assert saved['chars']==chars and saved['arm']==arm and saved['updates']==UPDATES
    model = make(kind,len(chars))
    model.load_state_dict(saved['weights'])
    net = fuse_decay(model.eval())
    fixed,levels = calibrate(*batch(net,val))
    rows = []
    for title,data in texts(chars,test,archive):
        p,x,y = batch(net,data)
        events = evidence(x)
        preds = (p,blend(p,events,fixed),read(p,x,levels,events))
        rows.append([kind,seed,arm,title,fixed,*levels[1:],
                     *[round(bpc(q,y),7) for q in preds]])
    with (folder/f'{kind}-{seed}-{arm}.csv').open('w',newline='') as f:
        csv.writer(f).writerows(rows)
    print(kind,seed,arm,fixed,levels,flush=True)


def combine(folder):
    results = []
    for kind in KINDS:
        for seed in range(3):
            for arm in ARMS:
                with (folder/f'{kind}-{seed}-{arm}.csv').open() as f:
                    rows = list(csv.reader(f))
                assert len(rows)==7
                results.extend(rows)
    with open('replay_results.csv','w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('model seed arm book prior len3 len4 len5 len6plus raw fixed adaptive'.split())
        out.writerows(results)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for arg in ('data','archive','folder'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--workers',type=int,default=cfg.experiment.single_workers)
    a = parser.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = [pool.submit(evaluate,a.data,a.archive,a.folder,k,s,m)
                for k in KINDS for s in range(3) for m in ARMS]
        for job in jobs:
            job.result()
    combine(a.folder)
