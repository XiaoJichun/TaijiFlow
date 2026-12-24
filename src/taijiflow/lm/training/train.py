from taijiflow.config import cfg
import argparse
import csv
from taijiflow.lm.data import corpus
import math
from .schedule import learning_rate
from pathlib import Path
import time
import torch
import torch.nn.functional as F
from taijiflow.lm.models.backbones import build, LOCAL, FLOW_LOCAL, KINDS, EXPERIMENTS, T

@torch.no_grad()
def score(model,data):
    model.eval()
    n = (len(data)-1)//T*T
    total = 0
    for x,y in zip(data[:n].view(-1,T).split(cfg.training.small.score_batch),data[1:n+1].view(-1,T).split(cfg.training.small.score_batch)):
        total += F.cross_entropy(model(x).flatten(0,1),y.flatten(),reduction='sum').item()
    return total/n/math.log(2)


def train(kind,seed,steps,corpus_data,folder):
    chars,data,val,test = corpus_data
    torch.manual_seed(seed)
    model = build(kind,len(chars))
    gen = torch.Generator().manual_seed(cfg.training.seed_offset+seed)
    opt = torch.optim.AdamW(model.parameters(),lr=cfg.training.lr,weight_decay=cfg.training.weight_decay)
    start = time.perf_counter()
    for i in range(steps):
        idx = torch.randint(len(data)-T,(cfg.training.small.batch_size,1),generator=gen)+torch.arange(T+1)
        tokens = data[idx]
        opt.param_groups[0]['lr'] = learning_rate(i, steps, cfg.training.lr, cfg.training.small.warmup)
        opt.zero_grad(set_to_none=True)
        logits = model(tokens[:,:-1])
        loss = F.cross_entropy(logits.flatten(0,1),tokens[:,1:].flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.training.clip_norm,error_if_nonfinite=True)
        opt.step()
    elapsed = time.perf_counter()-start
    valid,held = score(model,val),score(model,test)
    row = [kind,seed,steps,steps*cfg.training.small.batch_size*T,sum(p.numel() for p in model.parameters()),
           round(elapsed,3),round(valid,6),round(held,6),round(2**held,5)]
    name = folder/f'{kind}-{seed}'
    torch.save(dict(weights=model.state_dict(),chars=chars,kind=kind),name.with_suffix('.pt'))
    with name.with_suffix('.csv').open('w') as f:
        csv.writer(f,lineterminator='\n').writerow(row)
    print(row,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('--models',nargs='+',choices=KINDS+EXPERIMENTS+LOCAL+FLOW_LOCAL,default=cfg.training.models)
    parser.add_argument('--seeds',type=int,nargs='+',default=cfg.training.seeds)
    parser.add_argument('--steps',type=int,default=cfg.training.small.steps)
    parser.add_argument('--folder',type=Path,default=Path(cfg.experiment.folders.training))
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(cfg.experiment.threads)
    data = corpus(args.data)
    print(len(data[0]),[len(d) for d in data[1:]],flush=True)
    for seed in args.seeds:
        for kind in args.models:
            train(kind,seed,args.steps,data,args.folder)
