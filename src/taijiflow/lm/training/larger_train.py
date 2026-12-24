"""Larger paired trial, one CPU worker per training run."""
from taijiflow.config import cfg
import argparse
from .schedule import learning_rate
from pathlib import Path
from time import perf_counter
import torch
from torch import nn
from torch.nn import functional as F
from taijiflow.lm.models.layers import make, KINDS, LENGTH
from taijiflow.lm.data import corpus

STEPS = cfg.training.large.steps


def fit(kind,seed,path,folder,factory=make):
    torch.set_num_threads(cfg.experiment.threads)
    chars,data,_,_ = corpus(path)
    torch.manual_seed(seed)
    model = factory(kind,len(chars))
    rng = torch.Generator().manual_seed(cfg.training.seed_offset+seed)
    opt = torch.optim.AdamW(model.parameters(),lr=cfg.training.lr,weight_decay=cfg.training.weight_decay)
    start = perf_counter()
    for i in range(STEPS):
        idx = torch.randint(len(data)-LENGTH,(cfg.training.large.batch_size,1),generator=rng)+torch.arange(LENGTH+1)
        x = data[idx]
        opt.param_groups[0]['lr'] = learning_rate(i, STEPS, cfg.training.lr, cfg.training.large.warmup)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x[:,:-1]).flatten(0,1),x[:,1:].flatten())
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),cfg.training.clip_norm,error_if_nonfinite=True)
        opt.step()
        if (i+1)%cfg.training.large.log_interval==0:
            print(kind,seed,i+1,round(loss.item(),3),round(perf_counter()-start,2),flush=True)
    elapsed = perf_counter()-start
    folder.mkdir(parents=True,exist_ok=True)
    torch.save(dict(weights=model.state_dict(),seconds=elapsed,chars=chars,steps=STEPS),
               folder/f'{kind}-{seed}.pt')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('model',choices=KINDS)
    p.add_argument('seed',type=int)
    args = p.parse_args()
    fit(args.model,args.seed,args.data,args.folder)
