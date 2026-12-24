"""Fixed-size replay for a single frozen-backbone residual head."""
from taijiflow.config import cfg
import argparse
import csv
import random
from pathlib import Path
import torch
from torch.nn import functional as F
from taijiflow.lm.continual.shared_head import head,backbone
from taijiflow.lm.continual.continual_lm import datasets,BOOKS
from taijiflow.lm.experiments.transfer_eval import mix
from taijiflow.lm.experiments.long_eval import bpc

CHUNK = cfg.continual.chunk
STEPS = cfg.continual.sequential_steps
CAPACITY = cfg.continual.capacity


class Reservoir:
    def __init__(self,seed):
        self.rng = random.Random(seed)
        self.seen = 0
        self.rows = []

    def add(self,row):
        self.seen += 1
        j = self.seen-1 if self.seen<=CAPACITY else self.rng.randrange(self.seen)
        if j<CAPACITY:
            packed = row.to(torch.uint8).clone()
            if j==len(self.rows):
                self.rows.append(packed)
            else:
                self.rows[j] = packed

    def draw(self):
        return self.rng.choice(self.rows).long()


def learn(net,m,stream,bank,*,average_last=0):
    # Freeze the bank during this stage, so draws represent earlier books.
    opt = torch.optim.AdamW(m.parameters(),lr=cfg.continual.head_lr)
    if not 0<=average_last<=len(stream):
        raise ValueError('invalid averaging length')
    if average_last:
        avg = [torch.zeros_like(p) for p in m.parameters()]
    for step,rows in enumerate(stream):
        x = rows
        if bank is not None and bank.rows:
            x = torch.cat((rows[:3],bank.draw()[None]))
        h = net[:-1](x[:,:-1])
        loss = F.cross_entropy((net[-1](h)+m(h)).flatten(0,1),x[:,1:].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),cfg.training.clip_norm,error_if_nonfinite=True)
        opt.step()
        count = step+1-len(stream)+average_last
        if count>0:
            with torch.no_grad():
                for a,p in zip(avg,m.parameters()):
                    a.lerp_(p,1/count)
    if average_last:
        with torch.no_grad():
            for p,a in zip(m.parameters(),avg):
                p.copy_(a)
    if bank is not None:
        for rows in stream:
            for row in rows:
                bank.add(row)


@torch.no_grad()
def prepare(net,test):
    z = test[:15*cfg.model.large.context+1]
    x,y = z[:-1].view(-1,(3*cfg.model.large.context)),z[1:].view(-1,(3*cfg.model.large.context))
    h = torch.cat([net[:-1](part) for part in x.view(-1,cfg.model.large.context).split(3)])
    h = h.reshape(*x.shape,-1)
    return x,y,h,net[-1](h)


@torch.no_grad()
def measure(m,cache):
    x,y,h,logits = cache
    p = logits.softmax(-1)
    q = (logits+m(h)).softmax(-1)
    fused = mix(x,[p,q])
    assert bpc(fused,y)<=min(bpc(p,y),bpc(q,y))+1/(3*cfg.model.large.context)+1e-6
    return [round(bpc(v,y),7) for v in (p,q,fused)]


def consolidate(module,previous,stage):
    # stage is the number of earlier books. No optimizer state crosses stages.
    with torch.no_grad():
        for param,old in zip(module.parameters(),previous):
            param.lerp_(old,stage/(stage+1))


def trial(path,archive,folder,seed,rotation,merge_only=False):
    torch.set_num_threads(cfg.experiment.threads)
    chars,data = datasets(path,archive)
    net = backbone(folder,seed,chars)
    original = {k:v.clone() for k,v in net.state_dict().items()}
    cache = [prepare(net,t) for _,_,t in data]
    result = []
    for mode in (('merge',) if merge_only else ('sequential','replay')):
        torch.manual_seed(seed)
        m = head('last',len(chars))
        bank = Reservoir(cfg.continual.reservoir_seed_offset+seed) if mode=='replay' else None
        for stage in range(3):
            book = 1+(rotation+stage)%3
            train = data[book][0]
            rng = torch.Generator().manual_seed(cfg.continual.stage_seed_offset+seed*10+book)
            starts = torch.randint(len(train)-CHUNK,(STEPS,4,1),generator=rng)
            stream = train[starts+torch.arange(CHUNK+1)]
            if mode=='merge' and stage:
                previous = [p.detach().clone() for p in m.parameters()]
            learn(net,m,stream,bank)
            if mode=='merge' and stage:
                consolidate(m,previous,stage)
                del previous
            for j,c in enumerate(cache):
                result.append([seed,rotation,mode,stage+1,BOOKS[book],BOOKS[j],*measure(m,c)])
        if bank:
            assert sum(r.numel()*r.element_size() for r in bank.rows)==len(bank.rows)*(CHUNK+1)
    assert all(torch.equal(t,original[k]) for k,t in net.state_dict().items())
    print(seed,rotation,'passed',flush=True)
    return result


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    parser = argparse.ArgumentParser()
    for name in ('data','archive','folder'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--workers',type=int,default=cfg.experiment.single_workers)
    parser.add_argument('--merge-only',action='store_true')
    a = parser.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = [pool.submit(trial,a.data,a.archive,a.folder,s,r,a.merge_only) for s in range(3) for r in range(3)]
        rows = [row for j in jobs for row in j.result()]
    with open('merge_results.csv' if a.merge_only else 'sequential_results.csv','w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed rotation mode stage training evaluation base head combined'.split())
        out.writerows(rows)
