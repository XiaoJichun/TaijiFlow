"""CPU checkpoint loading for the small and million-parameter models."""
import torch
from .backbones import build
from .million import make


def load_model(path):
    ck = torch.load(path,weights_only=True,map_location='cpu')
    model = build(ck['kind'],len(ck['chars']))
    model.load_state_dict(ck['weights'])
    return model.eval(),ck['chars']


def load(folder,kind,chars,seed):
    saved = torch.load(folder/f'{kind}-{seed}.pt',weights_only=True,map_location="cpu")
    if saved['chars'] != chars:
        raise ValueError('checkpoint vocabulary does not match corpus')
    net = make(kind,len(chars))
    net.load_state_dict(saved['weights'])
    return net.requires_grad_(False).eval()
