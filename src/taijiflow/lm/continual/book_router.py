"""Small causal router trained from each source's training split only."""
from taijiflow.config import cfg
from pathlib import Path
import csv
from copy import deepcopy
import argparse
import torch
from taijiflow.lm.continual.continual_lm import datasets, fresh, add_low_rank, logp, route, bpc, BOOKS, T, HERE
from taijiflow.lm.models.checkpoints import load_model


def fit(data,vocab):
    tables = []
    for train,_,_ in data:
        seq = train[:100000]
        ids = seq[:-1]*vocab+seq[1:]
        counts = torch.bincount(ids,minlength=vocab**2).reshape(vocab,vocab).float()+.5
        tables.append((counts/counts.sum(1,keepdim=True)).log())
    return torch.stack(tables)


def decisions(tables,x):
    """x is [blocks,T]. First block uses base. Never inspect the current block."""
    evidence = tables[:,x[:,:-1],x[:,1:]].sum(-1)
    selected = route(evidence.unsqueeze(-1))[2]
    return selected


def attach(kind,path,base=None):
    if base is None:
        model = fresh(kind,'independent',0)
    else:
        # Inference only. Share immutable parameters, keep adapter modules private.
        shared = {id(t):t for t in (*base.parameters(),*base.buffers())}
        model = add_low_rank(deepcopy(base,shared))
    state = torch.load(path,map_location='cpu',weights_only=True)
    expected = {n for n,p in model.named_parameters() if p.requires_grad}
    if set(state)!=expected:
        raise ValueError('incorrect adapter keys')
    model.load_state_dict(state,strict=False)
    return model.eval().requires_grad_(False)


def stream(ids):
    # 16 consecutive blocks per source, repeated without signalling switches.
    blocks = min(len(x)//16 for x in ids)
    return torch.stack([x[:16*blocks].view(blocks,16,*x.shape[1:])
                        for x in ids],dim=1).flatten(0,2)


@torch.inference_mode()
def run(data,chars,folder):
    tables = fit(data,len(chars))
    torch.save(tables,HERE/'book-tables.pt')
    inputs = [d[2][:(len(d[2])-1)//T*T].view(-1,T) for d in data]
    xt = stream(inputs)
    labels = torch.arange(4).repeat_interleave(16).repeat(len(xt)//64)
    with open('book_routes.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('kind,run,method,domain,bpc,domain_accuracy'.split(','))
        for kind in ('pair','mamba'):
            base,_ = load_model(HERE/f'{kind}-0.pt')
            for seed in range(3):
                logs = []
                for name in BOOKS:
                    if name=='shakespeare':
                        expert = base
                    else:
                        # The adapter for this book depends on seed and task only.
                        # Run 0 is normally kept for deployment. Other runs must
                        # be explicitly present to evaluate their own weights.
                        path = folder/f'{kind}-{name}-{seed}.pt'
                        expert = attach(kind,path)
                    logs.append([logp(expert,d[2]) for d in data])
                replay,_ = load_model(HERE/f'{kind}-0.pt')
                replay.load_state_dict(torch.load(folder/f'{kind}-replay-{seed}.pt',
                                                  map_location='cpu',weights_only=True))
                replay_lp = [logp(replay,d[2]) for d in data]
                def report(name,seq,truth,all_logs,last):
                    ids = decisions(tables,seq)
                    scores = torch.stack(all_logs)
                    hard,mix,learned = route(scores)
                    idx = torch.arange(len(seq))
                    dual = route(torch.stack([scores[0],last]))[1]
                    for method,outcome,which in (
                        ('base',scores[0],None),('dual',dual,None),('replay',last,None),('explicit',scores[truth,idx],truth),
                        ('auto',hard,learned),('mixture',mix,None),
                        ('bigram',scores[ids,idx],ids)):
                        acc = (which==truth).float().mean().item() if which is not None else ''
                        out.writerow([kind,seed,method,name,bpc(outcome),acc])
                for i,name in enumerate(BOOKS):
                    report(name,inputs[i],torch.full((len(inputs[i]),),i),[e[i] for e in logs],replay_lp[i])
                report('switch',xt,labels,[stream(e) for e in logs],stream(replay_lp))
                f.flush()


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('text',type=Path)
    p.add_argument('archive',type=Path)
    p.add_argument('--folder',type=Path,default=Path(cfg.experiment.folders.continual))
    args = p.parse_args()
    torch.set_num_threads(cfg.experiment.threads)
    chars,data = datasets(args.text,args.archive)
    run(data,chars,args.folder)
