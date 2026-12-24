"""Offline paired scoring and actual one-model-at-a-time inference timing."""
from taijiflow.config import cfg
import argparse
import csv
from pathlib import Path
from time import perf_counter
from statistics import median
import torch
from tools.lm.demos.adapt_demo import ensemble,predict
from taijiflow.lm.continual.book_router import attach
from taijiflow.lm.continual.continual_lm import BOOKS, HERE, T, datasets, logp, bpc, route
from taijiflow.lm.models.checkpoints import load_model
from taijiflow.lm.continual.fast_router import load, blocks, switch, block_scores, routes, predict_one


def profile(kind,mode,seq,table,h,cap=None):
    models,_ = ensemble(kind,mode)
    def run(fast):
        if cap is not None:
            it = predict_one(models,seq,table,h,cap if fast else None)
        else:
            it = predict_one(models,seq,table,h) if fast else predict(models,seq)
        for p,_ in it:
            p.argmax(-1)
    timings = {False:[],True:[]}
    for fast in timings:
        run(fast)
    for repeat in range(5):
        for fast in (bool(repeat%2),not bool(repeat%2)):
            start = perf_counter()
            run(fast)
            timings[fast].append(1000*(perf_counter()-start)/(len(seq)//T))
    return [round(median(timings[x]),5) for x in (False,True)]


@torch.inference_mode()
def run(data,folder):
    net_table,horizons = load()
    inputs = [blocks(d[2]) for d in data]
    # Same 16-block source rotation and per-book targets as the preceding benchmark.
    seq = switch(inputs)
    labels = [torch.full((len(x),),i) for i,x in enumerate(inputs)]
    streams = list(zip(BOOKS,inputs,labels))+[('switch',seq,switch(labels))]
    with open('fast_results.csv','w') as f,open('fast_cost.csv','w') as g:
        wr = csv.writer(f,lineterminator='\n')
        cost = csv.writer(g,lineterminator='\n')
        wr.writerow('model,run,mode,source,horizon,old_bpc,fast_bpc,route_acc,first_acc,stable_acc'.split(','))
        cost.writerow(['model','mode','ms_before','ms_after','speedup'])
        for kind in ('pair','mamba'):
            base,_ = load_model(HERE/f'{kind}-0.pt')
            ref = [logp(base,d[2]) for d in data]
            for seed in range(3):
                models = [attach(kind,folder/f'{kind}-{name}-{seed}.pt') for name in BOOKS[1:]]
                replay,_ = load_model(HERE/f'{kind}-0.pt')
                replay.load_state_dict(torch.load(folder/f'{kind}-replay-{seed}.pt',
                                                  weights_only=True,map_location='cpu'))
                for mode,experts in [('dual',[replay]),('mixture',models)]:
                    h = horizons[mode]
                    scores = [ref]+[[logp(expert,d[2]) for d in data] for expert in experts]
                    for j,(name,x,y) in enumerate(streams):
                        logs = torch.stack([e[j] if j<4 else switch(e) for e in scores])
                        _,prior,_ = route(logs)
                        dual = mode=='dual'
                        selected = routes(block_scores(net_table,x),h,dual)
                        truth = y.ne(0).long() if dual else y
                        exact = logs[selected,torch.arange(len(x))]
                        ok = selected==truth
                        first,stable = '', ''
                        if name=='switch':
                            by_pos = ok.reshape(-1,16).float()
                            first = by_pos[1:,0].mean().item()
                            stable = by_pos[:,h:].mean().item()
                        wr.writerow([kind,seed,mode,name,h,bpc(prior),bpc(exact),
                                     ok.float().mean().item(),first,stable])
                    f.flush()
                    if seed==0:
                        ms = profile(kind,mode,seq[:128].flatten(),net_table,h)
                        cost.writerow([kind,mode,*ms,round(ms[0]/ms[1],3)])
                        g.flush()
                        print(kind,mode,ms,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('text',type=Path)
    p.add_argument('archive',type=Path)
    p.add_argument('--folder',type=Path,default=Path(cfg.experiment.folders.continual))
    args = p.parse_args()
    torch.set_num_threads(cfg.experiment.threads)
    _,data = datasets(args.text,args.archive)
    run(data,args.folder)
