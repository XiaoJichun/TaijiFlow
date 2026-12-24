"""Sequential character LM adaptation. Never use book IDs for online mixing."""
from taijiflow.config import cfg
from taijiflow.assets import LM as ASSETS
import argparse
import csv
import hashlib
import math
from pathlib import Path
import unicodedata
import zipfile

import torch
from torch import nn
import torch.nn.functional as F
from taijiflow.lm.models.checkpoints import load_model
from taijiflow.lm.models.backbones import T
from taijiflow.lm.data import corpus

HERE = ASSETS
ZIP_HASH = '2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611'
BOOKS = ('shakespeare','carroll-alice','austen-emma','melville-moby_dick')
METHODS = ('full','replay','shared','independent')
RANK = cfg.continual.adapter_rank


def datasets(text, archive):
    chars,train,valid,test = corpus(text)
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=ZIP_HASH:
        raise ValueError('Unexpected NLTK archive')
    ids = {ch:i for i,ch in enumerate(chars)}
    data = [(train,valid,test)]
    with zipfile.ZipFile(archive) as z:
        for name in BOOKS[1:]:
            source = z.read('gutenberg/'+name+'.txt').decode('latin1')
            clean = unicodedata.normalize('NFKD',source).replace('\r\n','\n')
            clean = clean.replace('\r','\n')
            t = torch.tensor([ids.get(c,ids[' ']) for c in clean])
            assert len(t)>=132768
            data.append((t[:100000],t[-32768:-16384],t[-16384:]))
    return chars,data


class LowRank(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.base = linear
        self.down = nn.Linear(linear.in_features,RANK,bias=False)
        self.up = nn.Linear(RANK,linear.out_features,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self,x):
        return self.base(x)+self.up(self.down(x))


def fresh(kind,mode,seed):
    torch.manual_seed(seed)
    model,chars = load_model(HERE/f'{kind}-0.pt')
    return add_low_rank(model) if mode in ('shared','independent') else model


def add_low_rank(model):
    model.requires_grad_(False)
    for layer in (model[1],model[2]):
        for i in (1,3):
            layer.ff[i] = LowRank(layer.ff[i])
    model[-1] = LowRank(model[-1])
    return model


def adapter(model):
    return {name:p.detach().clone() for name,p in model.named_parameters() if p.requires_grad}


def windows(data,count,rng):
    start = torch.randint(len(data)-T,(count,1),generator=rng)
    return data[start+torch.arange(T+1)]


def update(model,mode,data,task,previous,seed,steps):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params,lr=cfg.continual.full_lr if mode in ('full','replay') else cfg.continual.adapter_lr)
    current = torch.Generator().manual_seed(seed)
    past = torch.Generator().manual_seed(seed+cfg.continual.past_seed_offset)
    model.train()
    for step in range(steps):
        x = windows(data[task][0],cfg.continual.batch_size,current)
        if mode=='replay':
            replay = cfg.continual.replay_windows
            for j in range(replay):
                old = previous[(replay*step+j)%len(previous)]
                x[cfg.continual.batch_size-replay+j] = windows(data[old][0],1,past)[0]
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x[:,:-1]).flatten(0,1),x[:,1:].flatten())
        loss.backward()
        nn.utils.clip_grad_norm_(params,cfg.training.clip_norm,error_if_nonfinite=True)
        opt.step()


@torch.no_grad()
def logp(model,tokens):
    model.eval()
    n = (len(tokens)-1)//T*T
    x,y = tokens[:n].view(-1,T),tokens[1:n+1].view(-1,T)
    out = torch.cat([model(b) for b in x.split(64)])
    return out.double().log_softmax(-1).gather(-1,y.unsqueeze(-1)).squeeze(-1)


def bpc(lp):
    return -lp.mean().item()/math.log(2)


def route(logs,horizon=cfg.continual.route_horizon):
    # [expert,block,position]. All scores used for a decision end before that block.
    totals = logs.sum(-1)
    prefix = F.pad(totals.cumsum(1),(1,0))
    left = (torch.arange(totals.size(1))-horizon).clamp_min(0)
    evidence = prefix[:,:-1]-prefix[:,left]
    selected = evidence.argmax(0)
    hard = logs[selected,torch.arange(logs.size(1))]
    log_weights = (evidence/4.).log_softmax(0)
    mixed = (logs+log_weights[:,:,None]).logsumexp(0)
    return hard,mixed,selected


def run(kind,run_id,steps,folder,data):
    order = [1,2,3]
    order = order[run_id:]+order[:run_id]
    base = fresh(kind,'full',42)
    ref = [logp(base,d[2]) for d in data]
    with (folder/f'{kind}-{run_id}.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('model,run,stage,added,method,domain,bpc,route_hit'.split(','))
        def record(stage,method,i,lp,hit=''):
            writer.writerow([kind,run_id,stage,BOOKS[order[stage-1]] if stage else '-',
                             method,BOOKS[i],round(bpc(lp),7),hit])
        for i,lp in enumerate(ref):
            record(0,'base',i,lp)
        for mode in METHODS:
            model = fresh(kind,mode,5000+run_id)
            experts = [ref]
            for stage,task in enumerate(order,1):
                if mode=='independent':
                    model = fresh(kind,mode,5000+run_id)
                update(model,mode,data,task,[0]+order[:stage-1],1000*run_id+task,steps)
                outputs = [logp(model,d[2]) for d in data]
                if mode=='replay':
                    torch.save(model.state_dict(),folder/f'{kind}-replay-{run_id}.pt')
                    for i,lp in enumerate(outputs):
                        _,mix,_ = route(torch.stack([ref[i],lp]))
                        record(stage,'dual',i,mix)
                if mode=='independent':
                    experts.append(outputs)
                    torch.save(adapter(model),folder/f'{kind}-{BOOKS[task]}-{run_id}.pt')
                    for i in range(4):
                        logs = torch.stack([e[i] for e in experts])
                        best = order.index(i)+1 if i in order[:stage] else 0
                        record(stage,'explicit',i,logs[best])
                        hard,mixture,ids = route(logs)
                        record(stage,'auto',i,hard,round((ids==best).float().mean().item(),6))
                        record(stage,'mixture',i,mixture)
                else:
                    for i,lp in enumerate(outputs):
                        record(stage,mode,i,lp)
                f.flush()
            print(kind,run_id,mode,'trainable',sum(p.numel() for p in model.parameters()
                  if p.requires_grad),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('text',type=Path)
    p.add_argument('archive',type=Path)
    p.add_argument('--folder',type=Path,default=Path(cfg.experiment.folders.continual))
    p.add_argument('--steps',type=int,default=cfg.continual.steps)
    p.add_argument('--run',type=int,choices=range(3),required=True)
    p.add_argument('--models',nargs='+',default=cfg.continual.models,choices=['pair','mamba'])
    args = p.parse_args()
    torch.set_num_threads(cfg.experiment.threads)
    args.folder.mkdir(parents=True,exist_ok=True)
    chars,data = datasets(args.text,args.archive)
    for kind in args.models:
        assert load_model(HERE/f'{kind}-0.pt')[1]==chars
        run(kind,args.run,args.steps,args.folder,data)
