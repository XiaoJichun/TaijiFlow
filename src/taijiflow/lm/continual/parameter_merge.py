"""Per-coordinate trust from the loss slope at the fixed baseline."""
from taijiflow.config import cfg
import torch
from torch.nn import functional as F


def coefficients(delta,prior_grad,current_grad,stage):
    old = prior_grad*stage
    scale = old.abs()+current_grad.abs()
    # Bound the correction. Opposing evidence cancels; a zero update stays neutral.
    return cfg.continual.merge.center-cfg.continual.merge.radius*delta.sign()*(old+current_grad)/scale.clamp_min(1e-20)


def merge(net,module,old,history,current,stage,shuffle=False):
    params = tuple(module.parameters())
    with torch.no_grad():
        changes = [p-a for p,a in zip(params,old)]
        for p,a in zip(params,old):
            p.copy_(torch.lerp(a,p,cfg.continual.merge.center))
    def gradient(x):
        with torch.no_grad():
            h = torch.cat([net[:-1](a) for a in x[:,:-1].split(4)])
            base = net[-1](h)
        loss = F.cross_entropy((base+module(h)).transpose(1,2),x[:,1:])
        return torch.autograd.grad(loss,params)
    prior = gradient(torch.stack(history).long())
    fresh = gradient(current)
    gen = torch.Generator().manual_seed(cfg.continual.merge.seed_offset+stage)
    total = 0.
    with torch.no_grad():
        for p,a,d,g,h in zip(params,old,changes,prior,fresh):
            alpha = coefficients(d,g,h,stage)
            if shuffle:
                alpha = alpha.flatten()[torch.randperm(alpha.numel(),generator=gen)].view_as(p)
            p.copy_(a+alpha*d)
            total += alpha.sum().item()
    return total/sum(p.numel() for p in params)
