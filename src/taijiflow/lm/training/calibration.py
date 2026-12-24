"""Validation-only fitting of feedback gains and hit bonuses."""
from taijiflow.config import cfg
import torch


def calibrate(base,y,states,clocks):
    scale = torch.tensor(clocks,dtype=torch.float64).sqrt()
    base = base.double()
    states = {k:states[k].double()*s for k,s in zip(clocks,scale)}
    gains = torch.zeros(len(clocks),dtype=torch.float64,requires_grad=True)
    opt = torch.optim.LBFGS([gains],lr=cfg.memory.calibration.optimizer_lr,max_iter=cfg.memory.calibration.scalar_iterations,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        scores = base+sum(g*states[k] for g,k in zip(gains,clocks))
        loss = torch.nn.functional.cross_entropy(scores.flatten(0,1),y.flatten())
        loss.backward()
        return loss
    opt.step(closure)
    return (gains.detach()*scale).float()


def bonus(base,ids,y):
    mask = ids>=0
    if not mask.any():
        return 0.
    picked = ids[mask]
    q = base[mask].double().softmax(-1).gather(1,picked[:,None]).logit()
    hits = (picked==y[mask]).sum()
    lo,hi = 0.,cfg.memory.calibration.max_bonus
    for _ in range(cfg.memory.calibration.bonus_iterations):
        mid = (lo+hi)/2
        if (q+mid).sigmoid().sum()<hits:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2
