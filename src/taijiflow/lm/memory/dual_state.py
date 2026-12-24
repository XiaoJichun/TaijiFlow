"""Causal feedback from the frozen LM's own previous prediction errors."""
from taijiflow.config import cfg
import math
import torch
from torch import nn
from torch.nn import functional as F
from taijiflow.lm.models.million import WIDTH

MODES = ('instant','fast','slow','dual')
RATES = (cfg.memory.fast_half_life, cfg.memory.slow_half_life)


def scan(errors,half):
    """Normalized exponential average with zero initial state."""
    if half==0:
        return errors
    n = errors.size(1)
    # Chunking keeps the largest inverse weight below 16.
    size = min(cfg.memory.scan_chunk,4*half)
    x = F.pad(errors,(0,0,0,(-n)%size)).unflatten(1,(-1,size))
    w = torch.exp2(-torch.arange(1,size+1,device=x.device,dtype=x.dtype)/half)[:,None]
    local = (x/w).cumsum(2)*(w*(-math.expm1(-math.log(2)/half)))
    state = torch.zeros_like(local[:,0,0])
    prefix = []
    for tail in local[:,:,-1].unbind(1):
        prefix.append(state)
        state = state*w[-1]+tail
    return (local+torch.stack(prefix,1).unsqueeze(2)*w).flatten(1,2)[:,:n]


def signals(x,base):
    # At position t, x[t] is known; its prediction came from t-1.
    errors = -base[:,:-1].softmax(-1)
    errors.scatter_add_(2,x[:,1:,None],torch.ones_like(errors[:,:,:1]))
    errors = F.pad(errors,(0,0,1,0))
    return {h:scan(errors,h) for h in (0,*RATES)}


class Readout(nn.Module):
    def __init__(self,vocab,mode):
        super().__init__()
        self.clocks = dict(instant=(0,0),fast=(RATES[0],)*2,slow=(RATES[1],)*2,dual=RATES)[mode]
        self.gate = nn.Linear(WIDTH,2)
        self.bias = nn.Linear(WIDTH,vocab)
        nn.init.zeros_(self.bias.weight)
        nn.init.zeros_(self.bias.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    @torch.no_grad()
    def step(self,h,base,token,cache=None):
        """Single observed character, current hidden vector and unadjusted logits."""
        if cache is None:
            error = torch.zeros_like(base)
            previous = {}
        else:
            probs,previous = cache
            error = F.one_hot(token,base.size(-1)).to(base)-probs
        updates = {}
        for half in set(self.clocks):
            decay = 2**(-1/half) if half else 0.
            # Apply the small residual directly to avoid rounding decay near 1.
            updates[half] = (previous[half].lerp(error, 1-decay)
                             if half in previous else (1-decay)*error)
        y = self(h[:,None],base[:,None],{k:v[:,None] for k,v in updates.items()})
        return y[:,0],(base.softmax(-1),updates)

    def forward(self,h,base,states):
        a,b = self.clocks
        gates = self.gate(h)
        return base+self.bias(h)+gates[:,:,:1]*states[a]+gates[:,:,1:]*states[b]


class ScalarFeedback(nn.Module):
    """Fixed validation gains. Retain only active clocks and previous base probabilities."""
    def __init__(self,fast_gain=0.,slow_gain=0.):
        super().__init__()
        self.register_buffer('gains',torch.tensor([fast_gain,slow_gain],dtype=torch.float32))

    @property
    def clocks(self):
        return tuple(k for k,g in zip(RATES,self.gains.tolist()) if g!=0.)

    def forward(self,base,states):
        return base+sum(self.gains[RATES.index(k)]*states[k] for k in self.clocks)

    @torch.no_grad()
    def step(self,base,token,cache=None):
        if cache is None:
            error = torch.zeros_like(base)
            previous = {}
        else:
            probs,previous = cache
            error = F.one_hot(token,base.size(-1)).to(base)-probs
        updates = {}
        for half in self.clocks:
            decay = 2**(-1/half)
            # Apply the small residual directly to avoid rounding decay near 1.
            updates[half] = (previous[half].lerp(error, 1-decay)
                             if half in previous else (1-decay)*error)
        return self(base,updates),(base.softmax(-1),updates)
