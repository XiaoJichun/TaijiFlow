"""Matched million-parameter models, with a dilation-only ablation."""
from taijiflow.config import cfg
from torch import nn
from taijiflow.lm.models.layers import Layer, KINDS

MODELS = KINDS+('dilated',)
WIDTH = cfg.model.million.width


def make(kind,vocab):
    if kind not in MODELS:
        raise ValueError(kind)
    spec = ('short','wide','wide') if kind in ('short_wide','dilated') else (kind,)*3
    layers = [Layer(k,WIDTH,cfg.model.million.block_budget) for k in spec]
    if kind=='dilated':
        for block,stride in zip(layers[1:],cfg.model.million.dilation):
            block.mix.conv.dilation = (stride,)
    return nn.Sequential(nn.Embedding(vocab,WIDTH),*layers,
                         nn.LayerNorm(WIDTH),nn.Linear(WIDTH,vocab))


