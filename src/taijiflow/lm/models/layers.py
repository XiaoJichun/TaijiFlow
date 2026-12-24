"""Shared residual blocks and the model factory."""
from taijiflow.config import cfg
from torch import nn
from taijiflow.lm.models.backbones import Attention, LocalMemory

WIDTH, HEADS, LENGTH = cfg.model.large.width, cfg.model.large.heads, cfg.model.large.context
KINDS = ('wide','short_wide','transformer')


class Layer(nn.Module):
    def __init__(self,kind,width=WIDTH,budget=cfg.model.large.block_budget):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.mix = (Attention(width,HEADS,LENGTH) if kind=='transformer'
                    else LocalMemory(kind,width))
        # Keep total parameters close across mixers by adjusting the FFN.
        size = sum(p.numel() for p in self.mix.parameters())
        hidden = round((budget-size-width)/(2*width+1))
        self.ff = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,hidden),
                                nn.GELU(),nn.Linear(hidden,width))

    def forward(self,x):
        x = x+self.mix(self.norm(x))
        return x+self.ff(x)


def make(kind,vocab):
    if kind not in KINDS:
        raise ValueError(kind)
    layers = ('short','wide','wide') if kind=='short_wide' else (kind,)*3
    return nn.Sequential(nn.Embedding(vocab,WIDTH),*(Layer(k) for k in layers),
                         nn.LayerNorm(WIDTH),nn.Linear(WIDTH,vocab))
