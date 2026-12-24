"""Frozen inference for the closed, one-alias-per-key recall benchmark."""
from copy import deepcopy

import torch
from torch import nn
from taijiflow.retrieval.models.routing import K, V, WIDTH


def last_positions(keys, wanted):
    """One final query per sequence, with last-write-wins semantics."""
    matched = keys == wanted[:, None]
    if not matched.any(1).all():
        raise ValueError("query without a stored value")
    return keys.shape[1] - 1 - matched.flip(1).int().argmax(1)


class EditableMemory(nn.Module):
    """Store rows in write-key coordinates. Explicit bank and occupancy per session."""
    def __init__(self, model, *, hard=False):
        super().__init__()
        if model.kind not in ('memory','memory_random'):
            raise ValueError('expected a matrix memory')
        self.hard = hard
        self.decoder = deepcopy(model.decode).eval().requires_grad_(False)
        with torch.no_grad():
            w, r = model.codes()
            score = r @ w.T
            ids = score.abs().argmax(1)
            if hard and ids.unique().numel() != K:
                raise ValueError('ambiguous aliases, use dense reads')
            self.register_buffer('ids', ids)
            self.register_buffer('coeff', score.gather(1,ids[:,None]) if hard else score)
            self.register_buffer('values',model.value.weight.detach().clone())

    def empty(self, batch):
        return (self.values.new_zeros(batch,K,WIDTH),
                torch.zeros(batch,K,dtype=torch.bool,device=self.values.device))

    def write(self, state, keys, values):
        # Mutates a caller-owned state. One update per sample.
        bank, present = state
        idx = torch.arange(len(bank), device=bank.device)
        bank[idx,keys] = self.values[values]
        present[idx,keys] = True

    def read(self, state, aliases):
        bank, present = state
        idx = torch.arange(len(bank),device=bank.device)[:,None]
        q = aliases.reshape(len(bank),-1)-K
        key = self.ids[q]
        if self.hard:
            if not present[idx,key].all():
                raise ValueError('query without a stored value')
            result = self.coeff[q]*bank[idx,key]
        else:
            result = self.coeff[q] @ bank
        return self.decoder(result).reshape(*aliases.shape,V)

    def forward(self,k,v):
        if self.hard:
            q = k[:,-1]-K
            pos = last_positions(k[:,:-1],self.ids[q])
            val = v.gather(1,pos[:,None]).squeeze(1)
            return self.decoder(self.coeff[q]*self.values[val])
        state = self.empty(len(k))
        for key,val in zip(k[:,:-1].T,v[:,:-1].T):
            self.write(state,key,val)
        return self.read(state,k[:,-1])
