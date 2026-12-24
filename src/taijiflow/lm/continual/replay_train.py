"""Matched continued pretraining from a frozen million-parameter checkpoint."""
from taijiflow.config import cfg
import argparse
import math
from pathlib import Path
import torch
from taijiflow.lm.training.schedule import learning_rate
from torch.nn import functional as F
from taijiflow.lm.continual.continual_lm import datasets,BOOKS
from taijiflow.lm.models.million import make
from taijiflow.lm.experiments.million_eval import BOOKS as HELD
from taijiflow.lm.models.layers import LENGTH
from taijiflow.lm.training.larger_train import STEPS

UPDATES = cfg.continual.replay_updates
KINDS = ('wide','transformer')
ARMS = ('source','mixed')


def stream(sets,seed,arm):
    rng = torch.Generator().manual_seed(cfg.continual.replay_seed_offset+seed)
    for step in range(UPDATES):
        # Identical relative sampling positions, first sequence always source.
        positions = torch.rand(2,generator=rng)
        second = 0 if arm=='source' else 1+step%3
        parts = []
        for u,index in zip(positions,(0,second)):
            data = sets[index][0]
            start = int(u.item()*(len(data)-LENGTH))
            parts.append(data[start:start+LENGTH+1])
        yield torch.stack(parts)


def fit(path,archive,folder,out,kind,seed,arm):
    torch.set_num_threads(cfg.experiment.threads)
    chars,sets = datasets(path,archive)
    assert not set(BOOKS[1:]).intersection(HELD)
    saved = torch.load(folder/f'{kind}-{seed}.pt',weights_only=True)
    assert saved['steps']==STEPS and chars==saved['chars']
    net = make(kind,len(chars))
    net.load_state_dict(saved['weights'])
    opt = torch.optim.AdamW(net.parameters(),lr=cfg.continual.replay_lr)
    for step,x in enumerate(stream(sets,seed,arm)):
        opt.param_groups[0]['lr'] = learning_rate(step, UPDATES, cfg.continual.replay_lr)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(x[:,:-1]).flatten(0,1),x[:,1:].flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),cfg.training.clip_norm,error_if_nonfinite=True)
        opt.step()
    out.mkdir(exist_ok=True,parents=True)
    torch.save(dict(weights=net.state_dict(),chars=chars,updates=UPDATES,arm=arm),
               out/f'{kind}-{seed}-{arm}.pt')
    print(kind,seed,arm,loss.item(),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for arg in ('data','archive','folder','out'):
        p.add_argument(arg,type=Path)
    p.add_argument('kind',choices=KINDS)
    p.add_argument('seed',type=int)
    p.add_argument('arm',choices=ARMS)
    a = p.parse_args()
    fit(a.data,a.archive,a.folder,a.out,a.kind,a.seed,a.arm)
