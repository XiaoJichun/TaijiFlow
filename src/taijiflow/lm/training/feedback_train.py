"""Train the feedback readouts on a frozen network."""
from taijiflow.config import cfg
import argparse
from .schedule import learning_rate
from pathlib import Path
import torch
from torch.nn import functional as F
from taijiflow.lm.data import corpus
from taijiflow.lm.models.checkpoints import load
from taijiflow.lm.memory.dual_state import MODES, Readout, signals

STEPS = cfg.training.feedback.steps


def train(path,folder,out,kind,seed):
    torch.set_num_threads(cfg.experiment.threads)
    chars,data,_,_ = corpus(path)
    net = load(folder,kind,chars,seed)
    gen = torch.Generator().manual_seed(cfg.training.feedback.seed_offset+seed)
    torch.manual_seed(seed)
    heads = {m:Readout(len(chars),m) for m in MODES}
    opts = {m:torch.optim.AdamW(layer.parameters(),lr=cfg.training.feedback.lr,weight_decay=cfg.training.weight_decay) for m,layer in heads.items()}
    for step in range(STEPS):
        x = data[torch.randint(len(data)-cfg.model.large.context,(cfg.training.feedback.batch_size,1),generator=gen)+torch.arange(cfg.model.large.context+1)]
        h = net[:-1](x[:,:-1])
        base = net[-1](h)
        states = signals(x[:,:-1],base)
        for m,layer in heads.items():
            opt = opts[m]
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]['lr'] = learning_rate(step, STEPS, cfg.training.feedback.lr)
            pred = layer(h,base,states)
            loss = F.cross_entropy(pred.flatten(0,1),x[:,1:].flatten())
            loss.backward()
            opt.step()
    out.mkdir(exist_ok=True,parents=True)
    torch.save({m:l.state_dict() for m,l in heads.items()},out/f'{kind}-{seed}.pt')
    print(kind,seed,'done',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('data','folder','out'):
        p.add_argument(name,type=Path)
    p.add_argument('kind',choices=('wide','transformer'))
    p.add_argument('seed',type=int)
    a = p.parse_args()
    train(a.data,a.folder,a.out,a.kind,a.seed)
