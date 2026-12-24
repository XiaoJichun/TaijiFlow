"""Bounded replay with training-only line search between successive heads."""
from taijiflow.config import cfg
import argparse
import copy
import csv
import itertools
from pathlib import Path
import torch
from torch.nn import functional as F
from taijiflow.lm.continual.sequential_head import (CHUNK,STEPS,CAPACITY,Reservoir,BOOKS,datasets,
                             backbone,head,learn,prepare,measure)

GRID = tuple(i/8 for i in range(9))


@torch.no_grad()
def select(net,module,old,history,current,stage,fixed=None):
    fresh = [p.detach().clone() for p in module.parameters()]
    def assign(alpha):
        for p,a,b in zip(module.parameters(),old,fresh):
            p.copy_(torch.lerp(a,b,alpha))
    if fixed is not None:
        assign(fixed)
        return fixed
    x = torch.cat((torch.stack(history).long(),current))
    h = torch.cat([net[:-1](a) for a in x[:,:-1].split(4)])
    logits = net[-1](h)
    def loss(alpha):
        assign(alpha)
        ce = F.cross_entropy((logits+module(h)).transpose(1,2),x[:,1:],reduction='none')
        return (stage*ce[:len(history)].mean()+ce[len(history):].mean()).item()
    best = min(GRID,key=loss)
    assign(best)
    return best


def trial(path,archive,folder,seed,order,parameter=False,average=False):
    torch.set_num_threads(cfg.experiment.threads)
    chars,data = datasets(path,archive)
    net = backbone(folder,seed,chars)
    original = {k:v.clone() for k,v in net.state_dict().items()}
    cache = [prepare(net,t) for _,_,t in data]
    torch.manual_seed(seed)
    m = head('last',len(chars))
    bank = Reservoir(cfg.continual.reservoir_seed_offset+seed)
    rows = []
    def update(model,memory,stage,mode):
        book = order[stage]
        train = data[book][0]
        rng = torch.Generator().manual_seed(cfg.continual.stage_seed_offset+seed*10+book)
        starts = torch.randint(len(train)-CHUNK,(STEPS,4,1),generator=rng)
        stream = train[starts+torch.arange(CHUNK+1)]
        old = [p.detach().clone() for p in model.parameters()]
        history = memory.rows.copy()
        learn(net,model,stream,memory,average_last=20 if mode.startswith("avg") else 0)
        alpha = 1.
        if stage and mode not in ('replay','avg'):
            # Fourth segments were displaced by replay and not trained this step.
            current = stream[:CAPACITY,3]
            if mode in ('coordinate','shuffle'):
                from taijiflow.lm.continual.parameter_merge import merge
                alpha = merge(net,model,old,history,current,stage,shuffle=mode=='shuffle')
            else:
                alpha = select(net,model,old,history,current,stage,.75 if mode in ('fixed','avg_fixed') else None)
        for j,c in enumerate(cache):
            rows.append([seed,''.join(map(str,order)),mode,stage+1,BOOKS[book],BOOKS[j],alpha,*measure(model,c)])
    update(m,bank,0,'shared')
    modes = ('replay','fixed','coordinate','shuffle') if parameter else ('replay','fixed','adaptive')
    if average:
        modes = ('avg','avg_fixed')
    for mode in modes:
        model,memory = copy.deepcopy(m),copy.deepcopy(bank)
        for stage in (1,2):
            update(model,memory,stage,mode)
    assert all(torch.equal(t,original[k]) for k,t in net.state_dict().items())
    print(seed,order,'checked',flush=True)
    return rows


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    parser = argparse.ArgumentParser()
    for name in ('data','archive','folder'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--workers',type=int,default=cfg.experiment.single_workers)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--parameter',action='store_true')
    group.add_argument('--average',action='store_true')
    a = parser.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = [pool.submit(trial,a.data,a.archive,a.folder,s,o,a.parameter,a.average)
                for s in range(3) for o in itertools.permutations((1,2,3))]
        rows = [r for job in jobs for r in job.result()]
    output = 'average_results.csv' if a.average else 'parameter_results.csv' if a.parameter else 'adaptive_merge.csv'
    with open(output,'w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('seed order mode stage training evaluation alpha base head combined'.split())
        writer.writerows(rows)
