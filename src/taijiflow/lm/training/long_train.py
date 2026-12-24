"""Train on 512-character windows at the previous 768k character budget."""
from taijiflow.config import cfg
from pathlib import Path
import argparse
from .schedule import learning_rate
import time
import torch
from taijiflow.lm.models.backbones import build,Attention,D,H,F
from taijiflow.lm.data import corpus

LENGTH = cfg.training.long.context
KINDS = ('transformer','wide','short_wide')


def make(kind,vocab):
    net = build(kind,vocab)
    for layer in net.modules():
        if isinstance(layer,Attention):
            freq = cfg.model.rotary_base**(-torch.arange(0,D//H,2).float()/(D//H))
            angle = torch.outer(torch.arange(LENGTH),freq)
            layer.cs,layer.sn = angle.cos(),angle.sin()
    return net


def fit(seed,kind,chars,data,folder):
    torch.manual_seed(seed)
    net = make(kind,len(chars))
    gen = torch.Generator().manual_seed(cfg.training.seed_offset+seed)
    opt = torch.optim.AdamW(net.parameters(),lr=cfg.training.lr,weight_decay=cfg.training.weight_decay)
    start = time.perf_counter()
    for i in range(cfg.training.long.steps):
        idx = torch.randint(len(data)-LENGTH,(cfg.training.long.batch_size,1),generator=gen)+torch.arange(LENGTH+1)
        tokens = data[idx]
        opt.param_groups[0]['lr'] = learning_rate(i, cfg.training.long.steps, cfg.training.lr, cfg.training.long.warmup)
        opt.zero_grad(set_to_none=True)
        logits = net(tokens[:,:-1])
        loss = F.cross_entropy(logits.flatten(0,1),tokens[:,1:].flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),cfg.training.clip_norm,error_if_nonfinite=True)
        opt.step()
    elapsed = time.perf_counter()-start
    print(kind,seed,elapsed,flush=True)
    torch.save(dict(weights=net.state_dict(),seconds=elapsed,chars=chars),folder/f'{kind}-{seed}.pt')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('seed',type=int)
    args = p.parse_args()
    torch.set_num_threads(cfg.experiment.threads)
    args.folder.mkdir(exist_ok=True,parents=True)
    chars,data,_,_ = corpus(args.data)
    for kind in KINDS:
        fit(args.seed,kind,chars,data,args.folder)
