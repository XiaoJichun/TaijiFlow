"""Frozen discrete retrieval with a compiled routing table."""
import torch
from torch import nn
from taijiflow.retrieval.models.routing import K, V
from taijiflow.retrieval.models.revision import last_positions


class Lookup(nn.Module):
    """Compile a fixed vocabulary model. Approximation, not equivalent logits."""
    def __init__(self, net):
        super().__init__()
        with torch.no_grad():
            ids, scores = net.match()
            if ids.unique().numel()!=K:
                raise ValueError("ambiguous routing, keep the original model")
            scale = torch.ones_like(scores) if net.kind=='compact' else scores
            logits = net.decode(scale[:,None,None]*net.value.weight[None])
            self.register_buffer('ids',ids)
            self.register_buffer('answers',logits.argmax(-1).to(torch.uint8))

    def step(self,k,v,bank=None,read=True):
        idx = torch.arange(len(k))
        if read:
            query = k-K
            value = bank[idx,self.ids[query]].long()
            if (value==V).any():
                raise ValueError("query without a stored value")
            return self.answers[query,value],bank
        if bank is None:
            bank = torch.full((len(k),K),V,dtype=torch.uint8)
        bank[idx,k] = v.to(torch.uint8)
        return None,bank

    def forward(self,k,v):
        q = k[:,-1]-K
        pos = last_positions(k[:,:-1],self.ids[q])
        value = v.gather(1,pos[:,None]).squeeze(1)
        return self.answers[q,value]
