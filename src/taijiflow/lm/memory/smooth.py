"""Four-parameter continuous readout fitted on held-out tokens."""
from taijiflow.config import cfg
import math
import torch


def gain(probability, confirmed, params):
    offset, slope = params[2:] if confirmed else params[:2]
    return max(0., offset - slope * math.log(max(probability, cfg.memory.probability_floor)))


def features(z, ids, strong):
    p = z.softmax(-1).gather(-1,ids.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    surprise = -p.double().clamp_min(cfg.memory.probability_floor).log()
    return torch.stack((~strong, surprise*(~strong), strong, surprise*strong),-1)


def fit(base, y, ids, design):
    # Only one logit changes. Its marginal likelihood gives the same optimum.
    hit = ids >= 0
    if not hit.any():
        return [0.] * 4
    a = base[hit].double()
    index = ids[hit][:,None]
    picked = a.gather(1,index).squeeze(1)
    odds = picked - a.scatter(1,index,-torch.inf).logsumexp(1)
    target = (ids[hit] == y[hit]).double()
    x = design[hit]
    coeff = torch.zeros(4,dtype=torch.double,requires_grad=True)
    opt = torch.optim.LBFGS([coeff],lr=cfg.memory.calibration.optimizer_lr,max_iter=cfg.memory.calibration.smooth_iterations,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(odds+x@coeff,target)
        loss.backward()
        return loss
    opt.step(closure)
    return coeff.detach().tolist()


def apply_gain(base, ids, design, params):
    delta = (design@design.new_tensor(params)).clamp_min(0).masked_fill(ids<0,0)
    return base.scatter_add(-1,ids.clamp_min(0).unsqueeze(-1),delta.to(base).unsqueeze(-1))
