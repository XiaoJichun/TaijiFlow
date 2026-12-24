"""Choose one expert using only completed blocks. CPU inference for fixed domains."""
from taijiflow.config import cfg
import argparse
from collections import deque
import torch
from torch import nn
import torch.nn.functional as F
from taijiflow.lm.continual.continual_lm import HERE, T, datasets
from pathlib import Path

BUCKETS = cfg.continual.router.buckets
# Selected by bounded_eval.py for the released quantized table.
EVIDENCE_CAP = vars(cfg.continual.evidence_cap)
HORIZONS = (1,2,3,4)
PATH = HERE/'fast-router.pt'


def features(x):
    # Hashed unigrams through four-grams. No token crosses a block boundary.
    parts = [x]
    h = x
    for length in range(2,5):
        h = (h[:,:-1]*131 + x[:,length-1:]) % BUCKETS
        parts.append(h)
    return torch.cat(parts,1)


def block_scores(table,x):
    indices = features(x)
    if isinstance(table,tuple):
        codes,scale = table
        return codes[indices].sum(1,dtype=torch.int32).double()*scale.double()
    return F.embedding_bag(indices,table,mode='sum')


def choose(scores,horizon,dual):
    if not len(scores):
        return 0
    logits = torch.stack(list(scores)[-horizon:]).sum(0)
    return decision(logits,dual)


def routes(scores,horizon,dual):
    prefix = F.pad(scores.cumsum(0),(0,0,1,0))
    evidence = prefix[:-1]-prefix[(torch.arange(len(scores))-horizon).clamp_min(0)]
    ids = ((evidence[:,1:].logsumexp(1)>evidence[:,0]).long()
           if dual else evidence.argmax(1))
    ids[0] = 0
    return ids


def update(state,score,cap):
    # Preserve the current decision. Bound only the prior for the next block.
    if state is None:
        return score
    return (state-state.max()).clamp_min(-cap)+score


def decision(state,dual):
    return int(state[1:].logsumexp(0)>state[0]) if dual else int(state.argmax())


def bounded_routes(scores,cap,dual):
    state = None
    ids = [0]
    for score in scores[:-1]:
        state = update(state,score,cap)
        ids.append(decision(state,dual))
    return torch.tensor(ids[:len(scores)])


def blocks(seq):
    return seq[:(len(seq)-1)//T*T].reshape(-1,T)


def switch(inputs,period=cfg.continual.router.period):
    repeats = min(len(x)//period for x in inputs)
    return torch.stack([x[:period*repeats].reshape(repeats,period,*x.shape[1:])
                        for x in inputs],dim=1).flatten(0,2)


def fit(data):
    torch.manual_seed(cfg.continual.router.seed)
    table = nn.Parameter(torch.zeros(BUCKETS,4))
    opt = torch.optim.AdamW([table],lr=cfg.continual.router.lr,weight_decay=cfg.continual.router_weight_decay)
    sources = torch.stack([d[0][:100000] for d in data])
    labels = torch.arange(4).repeat_interleave(32)
    for _ in range(cfg.continual.router.steps):
        idx = torch.randint(100000-T+1,(128,1))+torch.arange(T)
        x = sources[labels[:,None],idx]
        loss = F.cross_entropy(block_scores(table,x),labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    # Global scale retained for binary posterior aggregation.
    scale = table.detach().abs().max()/127
    quant = (table.detach()/scale).round().to(torch.int8)
    restored = (quant,scale)
    valid = [blocks(d[1]) for d in data]
    streams = valid+[switch(valid)]
    truth = [torch.full((len(x),),i) for i,x in enumerate(valid)]
    truth.append(switch(truth))
    scores = [block_scores(restored,x) for x in streams]
    chosen = {}
    for dual in (True,False):
        def cost(h):
            err = [(routes(s,h,dual)!=(y.ne(0).long() if dual else y)).float().mean()
                   for s,y in zip(scores,truth)]
            return (.5*err[-1]+.5*torch.stack(err[:-1]).mean()).item()
        chosen['dual' if dual else 'mixture'] = min(HORIZONS,key=cost)
        print('dual' if dual else 'mixture', [(h,round(cost(h),4)) for h in HORIZONS])
    return dict(table=quant,scale=scale,horizons=chosen)


def load():
    ck = torch.load(PATH,weights_only=True,map_location='cpu')
    return (ck['table'],ck['scale']),ck['horizons']


@torch.inference_mode()
def predict_one(models,ids,table,horizon,cap=None):
    history = deque(maxlen=horizon)
    state = None
    for start in range(0,len(ids),T):
        block = ids[start:start+T]
        if cap is None:
            selected = choose(history,horizon,len(models)==2)
        else:
            selected = 0 if state is None else decision(state,len(models)==2)
        pred = models[selected](block[None])[0].double().log_softmax(-1)
        if len(block)==T:
            score = block_scores(table,block[None])[0]
            if cap is None:
                history.append(score)
            else:
                state = update(state,score,cap)
        yield pred,F.one_hot(torch.tensor(selected),len(models)).float()


if __name__=='__main__':
    torch.set_num_threads(cfg.experiment.threads)
    p = argparse.ArgumentParser()
    p.add_argument('text',type=Path)
    p.add_argument('archive',type=Path)
    args = p.parse_args()
    chars,data = datasets(args.text,args.archive)
    torch.save(fit(data),PATH)
