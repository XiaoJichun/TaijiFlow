"""Bounded stage-balanced replay. Only training windows enter selection."""
from taijiflow.config import cfg
import argparse
import copy
import csv
import itertools
import random
import unicodedata
import zipfile
from pathlib import Path
import torch
from torch.nn import functional as F
from taijiflow.lm.continual.sequential_head import (BOOKS,CHUNK,STEPS,CAPACITY,backbone,datasets,head,
                             prepare,measure,learn,Reservoir)

MODES = ('balanced','coverage','hard','representative')


class Bank(Reservoir):
    def add(self,row):
        # learn() appends individual examples. Replace them in bulk after merging.
        pass

    def replace(self,candidates,rank,stage):
        n = CAPACITY//stage
        self.rows = self.rows[:CAPACITY-n]+[candidates[i].byte().clone() for i in rank[:n]]
        assert len(self.rows)==CAPACITY


def cover(candidates,n):
    grams = []
    for seq in candidates.tolist():
        text = bytes(seq)
        grams.append({text[j:j+4] for j in range(len(text)-3)})
    indices = []
    available = list(range(len(grams)))
    for _ in range(n):
        i = max(available,key=lambda j:len(grams[j]))
        indices.append(i)
        available.remove(i)
        for j in available:
            grams[j].difference_update(grams[i])
    return indices


def representative(features,n):
    # Greedily approximate the average predicted-minus-observed distribution.
    target = features.mean(0)
    total = torch.zeros_like(target)
    used = torch.zeros(len(features),dtype=torch.bool)
    selected = []
    for k in range(1,n+1):
        dist = (features+total-k*target).square().sum(1)
        i = dist.masked_fill(used,float('inf')).argmin().item()
        selected.append(i)
        used[i] = True
        total += features[i]
    return selected


@torch.no_grad()
def signals(net,m,candidates):
    losses,features = [],[]
    for x in candidates.split(4):
        h = net[:-1](x[:,:-1])
        logits = net[-1](h)+m(h)
        losses.append(F.cross_entropy(logits.transpose(1,2),x[:,1:],reduction='none').mean(1))
        err = logits.softmax(-1)
        err.scatter_add_(2,x[:,1:,None],-torch.ones_like(err[:,:,:1]))
        features.append(err.mean(1))
    return torch.cat(losses),torch.cat(features)


def trial(path,archive,folder,seed,order,confirm=False):
    torch.set_num_threads(cfg.experiment.threads)
    chars,data = datasets(path,archive)
    titles = BOOKS
    modes = MODES
    if confirm:
        titles = ('shakespeare','bryant-stories','chesterton-thursday','milton-paradise')
        modes = ('fixed','balanced','representative')
        ids = {c:i for i,c in enumerate(chars)}
        data = data[:1]
        with zipfile.ZipFile(archive) as z:
            for title in titles[1:]:
                source = z.read('gutenberg/'+title+'.txt').decode('latin1')
                clean = unicodedata.normalize('NFKD',source).replace('\r\n','\n').replace('\r','\n')
                t = torch.tensor([ids.get(c,ids[' ']) for c in clean])
                assert len(t)>=132768
                data.append((t[:100000],t[-32768:-16384],t[-16384:]))
    net = backbone(folder,seed,chars)
    reference = {k:v.clone() for k,v in net.state_dict().items()}
    test = [prepare(net,t) for _,_,t in data]
    torch.manual_seed(seed)
    initial = head('last',len(chars))
    streams = []
    for book in order:
        train = data[book][0]
        rng = torch.Generator().manual_seed(cfg.continual.stage_seed_offset+seed*10+book)
        starts = torch.randint(len(train)-CHUNK,(STEPS,4,1),generator=rng)
        streams.append(train[starts+torch.arange(CHUNK+1)])
    learn(net,initial,streams[0],None)
    results = []
    def record(model,stage,mode):
        for j,c in enumerate(test):
            results.append([seed,''.join(map(str,order)),mode,stage,titles[order[stage-1]],titles[j],*measure(model,c)])
    record(initial,1,'shared')
    for mode in modes:
        m = copy.deepcopy(initial)
        bank = (Reservoir if mode=="fixed" else Bank)(cfg.continual.reservoir_seed_offset+seed)
        for stage,stream in enumerate(streams,1):
            if stage>1:
                previous = [p.detach().clone() for p in m.parameters()]
                learn(net,m,stream,bank)
                with torch.no_grad():
                    for p,a in zip(m.parameters(),previous):
                        p.copy_(torch.lerp(a,p,.75))
                record(m,stage,mode)
            if stage==3:
                break
            candidates = stream.flatten(0,1)
            if mode=='fixed':
                if stage==1:
                    for row in candidates:
                        bank.add(row)
                continue
            n = CAPACITY//stage
            if mode=='balanced':
                rank = random.Random(9000+seed*10+stage).sample(range(len(candidates)),n)
            elif mode=='coverage':
                rank = cover(candidates,n)
            else:
                losses,features = signals(net,m,candidates)
                rank = losses.topk(n).indices.tolist() if mode=='hard' else representative(features,n)
            bank.replace(candidates,rank,stage)
    assert all(torch.equal(p,reference[k]) for k,p in net.state_dict().items())
    print(seed,order,flush=True)
    return results


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    p = argparse.ArgumentParser()
    for name in ('data','archive','folder'):
        p.add_argument(name,type=Path)
    p.add_argument('--workers',type=int,default=cfg.experiment.single_workers)
    p.add_argument('--confirm',action='store_true')
    a = p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = [pool.submit(trial,a.data,a.archive,a.folder,s,o,a.confirm)
                for s in range(3) for o in itertools.permutations((1,2,3))]
        rows = [row for job in jobs for row in job.result()]
    with open('selection_confirm.csv' if a.confirm else 'selection_results.csv','w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('seed order mode stage training evaluation base head combined'.split())
        writer.writerows(rows)
