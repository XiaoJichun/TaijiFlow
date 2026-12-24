"""Associative recall with disjoint write and query vocabularies."""
from taijiflow.config import cfg
import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from taijiflow.retrieval.models.recall import Recall, K, V, D, batch

KINDS = ('transformer','compact','memory','memory_random')
WIDTH = cfg.retrieval.routing_width


def alias_map(seed):
    return K + torch.randperm(K, generator=torch.Generator().manual_seed(8000+seed))


def sample(gen, aliases, b, n, split):
    k,v,y,pos = batch(gen,b,n,split)
    k[:,-1] = aliases[k[:,-1]]
    return k,v,y,pos


class Binding(nn.Module):
    """Bind the two roles via an outer product. No slot ID or alignment label."""
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.write = nn.Embedding(K,K)
        self.read = nn.Embedding(K,K)
        self.value = nn.Embedding(V,WIDTH)
        self.decode = nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,V))
        if kind != 'memory_random':
            nn.init.orthogonal_(self.write.weight)

    def codes(self):
        return F.normalize(self.write.weight), F.normalize(self.read.weight)

    def match(self):
        w,r = self.codes()
        scores = r @ w.T
        rank = scores if self.kind == 'compact' else scores.abs()
        ids = rank.argmax(1)
        return ids, scores.gather(1,ids[:,None]).squeeze(1)

    def forward(self,k,v,last_only=False):
        w,r = self.codes()
        keys, q = w[k[:,:-1]], r[k[:,-1]-K].unsqueeze(1)
        vals = self.value(v[:,:-1])
        if self.kind == 'compact':
            weights = (q @ keys.transpose(1,2)*cfg.retrieval.routing_scale).softmax(-1)
            out = weights @ vals
        elif last_only:
            # For one final query, reassociate products without forming the bank.
            out = (q @ keys.transpose(1,2)) @ vals
        else:
            state = keys.transpose(1,2) @ vals
            out = q @ state
        return self.decode(out[:,0])

    def step(self,k,v,state=None,read=True):
        w,r = self.codes()
        if read:
            q = r[k-K].unsqueeze(1)
            if self.kind == 'compact':
                keys,vals = state
                out = (q @ keys.transpose(1,2)*cfg.retrieval.routing_scale).softmax(-1) @ vals
            else:
                out = q @ state
            return self.decode(out[:,0]),state
        key,val = w[k],self.value(v)
        if self.kind == 'compact':
            state = ((key[:,None],val[:,None]) if state is None else
                     (torch.cat((state[0],key[:,None]),1),torch.cat((state[1],val[:,None]),1)))
        else:
            delta = key.unsqueeze(2)*val.unsqueeze(1)
            state = delta if state is None else state+delta
        return None,state


def build(kind):
    if kind == 'transformer':
        net = Recall(kind)
        net.key = nn.Embedding(2*K,D)
        return net
    return Binding(kind)


@torch.no_grad()
def assess(net,seed,aliases,split,n):
    gen = torch.Generator().manual_seed(10000+100*seed+n)
    hits = 0
    for _ in range(cfg.retrieval.eval_examples//cfg.retrieval.batch_size):
        k,v,y,_ = sample(gen,aliases,cfg.retrieval.batch_size,n,split)
        hits += (net(k,v).argmax(1)==y).sum().item()
    return hits


def run(seed,steps,output,models):
    torch.set_num_threads(cfg.experiment.threads)
    aliases = alias_map(seed)
    output.mkdir(exist_ok=True,parents=True)
    with (output/f'run{seed}.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('seed,model,params,train,steps,test,n,hits,total,aligned'.split(','))
        for split in ('all','seen'):
            for kind in models:
                torch.manual_seed(seed)
                net = build(kind)
                opt = torch.optim.AdamW(net.parameters(),lr=cfg.retrieval.lr)
                gen = torch.Generator().manual_seed(cfg.retrieval.train_seed_offset+seed)
                for _ in range(steps):
                    k,v,y,_ = sample(gen,aliases,cfg.retrieval.batch_size,cfg.retrieval.train_records,split)
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(net(k,v),y)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(),cfg.retrieval.clip_norm)
                    opt.step()
                net.eval()
                matched = ''
                if kind!='transformer':
                    with torch.no_grad():
                        matched = (net.match()[0]==aliases.argsort()).sum().item()
                tests = [('all',n) for n in (4,8,16,32)] if split=='all' else [('seen',8),('unseen',8)]
                scores = []
                for test,n in tests:
                    hits = assess(net,seed,aliases,test,n)
                    scores.append(hits)
                    writer.writerow([seed,kind,sum(p.numel() for p in net.parameters()),
                                     split,steps,test,n,hits,cfg.retrieval.eval_examples,matched])
                f.flush()
                print(seed,kind,split,scores,matched,flush=True)
                torch.save(net.state_dict(),output/f'{kind}-{split}-{seed}.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,default=cfg.retrieval.steps)
    parser.add_argument('--seed',type=int,default=cfg.retrieval.seed)
    parser.add_argument('--output',type=Path,default=Path(cfg.experiment.folders.training))
    parser.add_argument('--models',nargs='+',choices=KINDS,default=cfg.retrieval.routing_models)
    args = parser.parse_args()
    run(args.seed,args.steps,args.output,args.models)
