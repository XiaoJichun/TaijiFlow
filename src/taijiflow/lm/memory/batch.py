"""Batch equivalents of streaming successor lookup and confidence grouping."""
from taijiflow.config import cfg
import torch
from .compact_address import memory_for, LOW_PROBABILITY as THRESHOLD


def matches(x, mode, logits=None):
    """Reset the successor table at every row boundary."""
    if mode == 'error29':
        if logits is None:
            raise ValueError('error29 requires raw logits for admission')
        return observe(x, logits, length=x.size(1))
    ids,flags = [],[]
    for seq in x.tolist():
        m = memory_for(mode)
        row,confirmed = [],[]
        for c in seq:
            hit = m.step(c)
            row.append(hit)
            confirmed.append(m.confirmed(hit))
        ids.append(row)
        flags.append(confirmed)
    return torch.tensor(ids),torch.tensor(flags)


def retrieve(x, mode, length, logits=None):
    """Reset memory every length tokens while retaining per-row feedback resets."""
    if mode == 'error29':
        if logits is None:
            raise ValueError('error29 requires raw logits for admission')
        return observe(x, logits, length)
    pieces = [matches(part,mode) for part in x.reshape(1,-1).split(length,dim=1)]
    return tuple(torch.cat(parts,1).view_as(x) for parts in zip(*pieces))


def observe(x,z,length=cfg.memory.memory_reset):
    # Reset prediction context at the same boundaries as slow feedback.
    surprise = torch.zeros_like(x,dtype=torch.bool)
    p = z[:,:-1].softmax(-1).gather(-1,x[:,1:,None]).squeeze(-1)
    surprise[:,1:] = p < THRESHOLD
    ids,flags = [],[]
    for i,(token,rare) in enumerate(zip(x.flatten().tolist(),surprise.flatten().tolist())):
        if i%length == 0:
            m = memory_for('error29')
        v = m.observe(token,rare)
        ids.append(v)
        flags.append(m.confirmed(v))
    return torch.tensor(ids).view_as(x),torch.tensor(flags).view_as(x)


def groups(ids,strong,z):
    low = z.softmax(-1).gather(-1,ids.clamp_min(0).unsqueeze(-1)).squeeze(-1)<THRESHOLD
    for flag in (~strong,strong):
        for mask in (~low,low):
            yield ids.masked_fill(~(flag & mask),-1)
