"""One frozen backbone with two alternative trainable residual heads."""
from taijiflow.config import cfg
import argparse
import math
from pathlib import Path
import torch
from taijiflow.lm.training.schedule import learning_rate
from torch import nn
from torch.nn import functional as F
from taijiflow.lm.models.million import make,WIDTH
from taijiflow.lm.continual.replay_train import stream,UPDATES,datasets

MODES = ('last','layers')


def features(net,x):
    h = net[0](x)
    states = []
    for i in range(1,4):
        h = net[i](h)
        states.append(F.layer_norm(h,(WIDTH,)))
    last = net[4](h)
    return net[5](last),last,torch.cat(states,-1)


def head(mode,vocab):
    # Keep residual heads near 33k parameters.
    dim,hidden = (WIDTH,128) if mode=='last' else (3*WIDTH,52)
    module = nn.Sequential(nn.Linear(dim,hidden),nn.SiLU(),nn.Linear(hidden,vocab))
    nn.init.zeros_(module[-1].weight)
    nn.init.zeros_(module[-1].bias)
    return module


def backbone(folder,seed,chars,suffix=''):
    saved = torch.load(folder/f'wide-{seed}{suffix}.pt',weights_only=True)
    assert saved['chars']==chars
    net = make('wide',len(chars))
    net.load_state_dict(saved['weights'])
    return net.eval().requires_grad_(False)


def fit(path,archive,folder,out,seed):
    torch.set_num_threads(cfg.experiment.threads)
    chars,sets = datasets(path,archive)
    net = backbone(folder,seed,chars)
    original = {k:t.clone() for k,t in net.state_dict().items()}
    torch.manual_seed(seed)
    heads = [head(m,len(chars)) for m in MODES]
    opts = [torch.optim.AdamW(m.parameters(),lr=cfg.continual.head_lr) for m in heads]
    for i,x in enumerate(stream(sets,seed,'mixed')):
        logits,*inputs = features(net,x[:,:-1])
        for m,opt,z in zip(heads,opts,inputs):
            opt.param_groups[0]['lr'] = learning_rate(i, UPDATES, cfg.continual.head_lr)
            opt.zero_grad(set_to_none=True)
            delta = m(z)
            if i==0:
                assert torch.count_nonzero(delta)==0
            loss = F.cross_entropy((logits+delta).flatten(0,1),x[:,1:].flatten())
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),cfg.training.clip_norm,error_if_nonfinite=True)
            opt.step()
    assert all(torch.equal(t,original[k]) for k,t in net.state_dict().items())
    out.mkdir(exist_ok=True,parents=True)
    for mode,m in zip(MODES,heads):
        torch.save(m.state_dict(),out/f'{mode}-{seed}.pt')
        print(seed,mode,sum(p.numel() for p in m.parameters()),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ('data','archive','initial','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('seed',type=int)
    a = parser.parse_args()
    fit(a.data,a.archive,a.initial,a.out,a.seed)
