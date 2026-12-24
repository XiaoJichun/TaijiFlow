"""Induce relation slots and a discard decision from final answers alone."""
from taijiflow.config import cfg
import json
import torch
from taijiflow.retrieval.memory.fact_memory import WEIGHTS,parse,QUESTION_FILLER

FACTS = (
    ('{n} lives in {c}', '{n} resides in {c}', "{n}'s home is in {c}", "{n}'s residence is {c}"),
    ('{n} works in {c}', '{n} is employed in {c}', "{n}'s office is in {c}", "{n}'s workplace is {c}"),
    ('{n} was born in {c}', '{n} came into the world in {c}', "{n}'s birthplace is {c}", "{n}'s city of birth is {c}"))
QUESTIONS = (
    ('Where does {n} live?', 'Where is the home of {n}?', "What is {n}'s residence?"),
    ('Where does {n} work?', 'Where is the office of {n}?', "What is {n}'s workplace?"),
    ('Where was {n} born?', 'What is the birthplace of {n}?', "What is {n}'s city of birth?"))
PREFIXES = ('{}.', 'Records confirm that {}.', 'It is confirmed that {}.',
            'Reports suggest that {}.', 'It is rumored that {}.', 'It is uncertain whether {}.')


def encode(phrases,question):
    rows = [parse(x.format(n='Adam',c='Rome'),question)[1] for x in phrases]
    vocab = sorted(set().union(*rows))
    return vocab,torch.tensor([[r.count(w) for w in vocab] for r in rows],dtype=torch.float)


def train(seed,balanced=True,filtered=True):
    writes,x = encode([p.format(s) for group in FACTS for s in group for p in PREFIXES],False)
    queries,y = encode([s for group in QUESTIONS for s in group],True)
    if filtered:
        keep = [i for i,w in enumerate(queries) if w not in QUESTION_FILLER]
        queries,y = [queries[i] for i in keep],y[:,keep]
    fact_relation = torch.tensor([r for r,group in enumerate(FACTS) for s in group for p in PREFIXES])
    ask_relation = torch.tensor([r for r,group in enumerate(QUESTIONS) for s in group])
    valid = torch.tensor([i<3 for group in FACTS for s in group for i in range(len(PREFIXES))])
    rng = torch.Generator().manual_seed(cfg.retrieval.fact.seed_offset+seed)
    a = torch.nn.Parameter(torch.randn(len(writes),4,generator=rng)*.15)
    b = torch.nn.Parameter(torch.randn(len(queries),3,generator=rng)*.15)
    opt = torch.optim.Adam([a,b],lr=cfg.retrieval.fact.lr)
    for _ in range(cfg.retrieval.fact.steps):
        rows = torch.randint(len(x),(cfg.retrieval.batch_size,8),generator=rng)
        query = torch.randint(len(y),(cfg.retrieval.batch_size,),generator=rng)
        values = torch.randint(16,rows.shape,generator=rng)
        # Only the synthetic answer generator knows which records are valid.
        ok = (fact_relation[rows]==ask_relation[query,None]) & valid[rows]
        last = (ok*torch.arange(1,9)).amax(1,keepdim=True)
        values = torch.nn.functional.pad(values,(1,0),value=16)
        target = values.gather(1,last)
        w = (x@a).softmax(-1)[rows][...,:3]
        logits = y@b
        if balanced:
            # Center each slot across the uniformly sampled question templates.
            logits = logits-logits.mean(0)
        q = logits.softmax(-1)[query]
        survival = (1-w).flip(1).cumprod(1).flip(1)
        mass = torch.nn.functional.pad(w,(0,0,1,0),value=1)*torch.nn.functional.pad(survival,(0,0,0,1),value=1)
        prob = (mass*q[:,None,:]*(values==target)[...,None]).sum((1,2))
        loss = -prob.clamp_min(1e-12).log().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    offset = (y@b).mean(0) if balanced else torch.zeros(3)
    print(seed,balanced,round(loss.item(),4),((y@b)-offset).argmax(1).tolist(),flush=True)
    return {'filtered':filtered,'offset':offset.detach().tolist(),'write':dict(zip(writes,a.detach().tolist())),'query':dict(zip(queries,b.detach().tolist()))}


if __name__=='__main__':
    torch.set_num_threads(cfg.experiment.threads)
    WEIGHTS.write_text(json.dumps(train(0),indent=2)+'\n')
