"""Learn ordered composite keys from retrieved values, never from address labels."""
from taijiflow.config import cfg
import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

N, V, D = 32, 16, cfg.retrieval.pair_width
KINDS = ('mixed', 'ordered')


def groups(held):
    ids = torch.arange(N*N)
    # Withhold 8 diagonals modulo N. Every component occurs in both partitions.
    return ids[((ids//N - ids%N) % 4 == 1) == held]


def aliases(seed):
    rng = torch.Generator().manual_seed(8300+seed)
    return torch.stack([torch.randperm(N,generator=rng) for _ in range(2)])


def sample(rng, maps, pool, count, batch=cfg.retrieval.batch_size):
    ranks = torch.rand(batch,len(pool),generator=rng)
    ids = pool[ranks.topk(count,sorted=False).indices]
    keys = torch.stack([ids//N,ids%N],-1)
    values = torch.randint(V,ids.shape,generator=rng)
    target = torch.randint(count,(batch,),generator=rng)
    idx = torch.arange(batch)
    query = maps[torch.arange(2),keys[idx,target]]
    return keys,values,query,values[idx,target]


class PairRouter(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.write = nn.Parameter(torch.randn(2,N,D))
        self.read = nn.Parameter(torch.randn(2,N,D))

    def scores(self,keys,query):
        role = torch.arange(2,device=keys.device)
        w = F.normalize(self.write,dim=-1)[role,keys]
        r = F.normalize(self.read,dim=-1)[role,query]
        if self.kind == 'mixed':
            # Summing before matching includes cross-position inner products.
            return (w.sum(2)*r.sum(1)[:,None]).sum(-1)
        return (w*r[:,None]).sum((-1,-2))

    def forward(self,keys,values,query):
        scores = self.scores(keys,query)*12
        # Sum probability mass over records with the same value.
        return scores.new_zeros(len(keys),V).scatter_add_(1,values,scores.softmax(1))

    @torch.no_grad()
    def compile(self):
        if self.kind != 'ordered':
            raise ValueError('only the position-wise score factors independently')
        scores = F.normalize(self.read,dim=-1) @ F.normalize(self.write,dim=-1).transpose(1,2)
        ids = scores.argmax(2)
        if any(row.unique().numel()!=N for row in ids):
            raise ValueError('ambiguous alignment, refuse compilation')
        return ids.to(torch.uint8).cpu()


@torch.no_grad()
def evaluate(model, seed, pool, n):
    rng = torch.Generator().manual_seed(62000+seed+n)
    hits = 0
    maps = aliases(seed)
    for _ in range(cfg.retrieval.eval_examples//cfg.retrieval.batch_size):
        k,v,q,y = sample(rng,maps,pool,n)
        hits += (model(k,v,q).argmax(1)==y).sum().item()
    return hits


def train(seed,kind,folder,steps):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(cfg.retrieval.pair_seed_offset+seed)
    net = PairRouter(kind)
    optimizer = torch.optim.AdamW(net.parameters(),lr=cfg.retrieval.pair_lr)
    pool = groups(False)
    maps = aliases(seed)
    for _ in range(steps):
        k,v,q,y = sample(rng,maps,pool,cfg.retrieval.train_records)
        probs = net(k,v,q)
        loss = F.nll_loss(probs.clamp_min(1e-15).log(),y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    net.eval()
    torch.save(net.state_dict(),folder/f'{kind}-{seed}.pt')
    return net


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=cfg.retrieval.seed)
    parser.add_argument('--steps',type=int,default=cfg.retrieval.steps)
    parser.add_argument('--folder',type=Path,default=Path(cfg.experiment.folders.pairs))
    args = parser.parse_args()
    torch.set_num_threads(cfg.experiment.threads)
    args.folder.mkdir(parents=True,exist_ok=True)
    with (args.folder/f'seed{args.seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['seed','steps','kind','split','records','hits','total','aligned'])
        for kind in KINDS:
            net = train(args.seed,kind,args.folder,args.steps)
            aligned = ''
            if kind=='ordered':
                aligned = int((net.compile()==aliases(args.seed).argsort(1)).sum())
            for split,pool,n in [('seen',groups(False),8),('held',groups(True),8),
                                 ('held',groups(True),32),('held',groups(True),128),
                                 ('all',torch.arange(N*N),1024)]:
                hits = evaluate(net,args.seed,pool,n)
                out.writerow([args.seed,args.steps,kind,split,n,hits,cfg.retrieval.eval_examples,aligned])
                print(args.seed,kind,split,n,hits,aligned,flush=True)
