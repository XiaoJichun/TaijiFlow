"""Fit evidence caps on validation streams and compare with fixed windows."""
from taijiflow.config import cfg
import argparse
import csv
from pathlib import Path
from statistics import mean
import torch
from tools.lm.demos.adapt_demo import ensemble
from taijiflow.lm.continual.book_router import attach
from taijiflow.lm.continual.continual_lm import BOOKS, HERE, T, bpc, datasets, logp
from tools.lm.evaluation.fast_eval import profile
from taijiflow.lm.continual.fast_router import block_scores, blocks, bounded_routes, load, routes, switch

PERIODS = cfg.experiment.switch_periods
CAPS = cfg.experiment.evidence_caps


def streams(inputs):
    for name, x in zip(BOOKS, inputs):
        yield name, x
    for k in PERIODS:
        yield str(k), switch(inputs, k)


def prepare(data, split, table):
    x = [blocks(d[split]) for d in data]
    y = [torch.full((len(v),), i) for i,v in enumerate(x)]
    return {name: (block_scores(table,v),t)
            for (name,v),(_,t) in zip(streams(x),streams(y))}


def select(valid, dual):
    def accuracy(cap):
        return mean((bounded_routes(s,cap,dual)==(t.ne(0) if dual else t))
                    .double().mean().item() for s,t in valid.values())
    return max(CAPS,key=accuracy)


def evaluate(data,folder):
    table,hs = load()
    valid = prepare(data,1,table)
    test = prepare(data,2,table)
    with open('bounded_results.csv','w',newline='') as f, open('bounded_cost.csv','w',newline='') as g:
        out = csv.writer(f,lineterminator='\n')
        cost = csv.writer(g,lineterminator='\n')
        out.writerow('model,mode,source,policy,acc,first,second,third,bpc0,bpc1,bpc2,mean'.split(','))
        cost.writerow(['model','mode','window_ms','bounded_ms'])
        for mode in ('dual','mixture'):
            dual = mode=='dual'
            cap = select(valid,dual)
            print(mode,cap,flush=True)
            choices = {}
            for name,(s,t) in test.items():
                for policy,ids in [('window',routes(s,hs[mode],dual)),
                                   ('bounded',bounded_routes(s,cap,dual))]:
                    hit = (ids==(t.ne(0) if dual else t)).double()
                    pos = hit.reshape(-1,int(name))[1:,:3].mean(0).tolist() if name.isdigit() else []
                    choices[name,policy] = ids,[round(v,6) for v in [hit.mean().item(),*pos]]+['']*(3-len(pos))
            for kind in ('pair','mamba'):
                base = ensemble(kind,'base')[0][0]
                def score(model):
                    return dict(streams([logp(model,d[2]) for d in data]))
                ref = score(base)
                values = {key:[] for key in choices}
                for seed in range(3):
                    if dual:
                        model = ensemble(kind,'base')[0][0]
                        model.load_state_dict(torch.load(folder/f'{kind}-replay-{seed}.pt',
                                                        weights_only=True,map_location='cpu'))
                        logs = [ref,score(model)]
                    else:
                        logs = [ref]+[score(attach(kind,folder/f'{kind}-{book}-{seed}.pt'))
                                      for book in BOOKS[1:]]
                    for key,(ids,_) in choices.items():
                        lp = torch.stack([d[key[0]] for d in logs])
                        values[key].append(bpc(lp[ids,torch.arange(len(ids))]))
                for key,vals in values.items():
                    out.writerow([kind,mode,*key,*choices[key][1],*[round(v,6) for v in vals+[mean(vals)]]])
                seq = switch([blocks(d[2]) for d in data])[:128].flatten()
                ms = profile(kind,mode,seq,table,hs[mode],cap)
                cost.writerow([kind,mode,*ms])
                print(kind,mode,ms,flush=True)
                f.flush()
                g.flush()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('text',type=Path)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--folder',type=Path,default=Path(cfg.experiment.folders.continual))
    args = parser.parse_args()
    torch.set_num_threads(cfg.experiment.threads)
    with torch.inference_mode():
        evaluate(datasets(args.text,args.archive)[1],args.folder)
