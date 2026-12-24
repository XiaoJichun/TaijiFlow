"""Paired cold and prefilled recall at identical table payload."""
from taijiflow.config import cfg
import argparse
import csv
import torch
from taijiflow.lm.memory.addressed import lookup
from taijiflow.lm.memory.compact_address import MODES,Compact

spec = cfg.recall

GAPS = spec.gaps


def trial(gap):
    torch.set_num_threads(cfg.experiment.threads)
    rng = torch.Generator().manual_seed(spec.marker_seed)
    for g in GAPS:
        data = torch.randint(64,(spec.samples,g+7),generator=rng)
        if gap==g:
            break
    data[:,0] = 64
    data[:,-3:] = data[:,:3]
    pre = torch.randint(64,(spec.samples,spec.prefill),generator=torch.Generator().manual_seed(spec.prefill_seed+gap))
    return data,pre


def recall(gap,warm,mode):
    x,pre = trial(gap)
    if warm:
        x = torch.cat([pre,x],1)
    if mode=='4096':
        pred = torch.cat([lookup(t,65,4096)[:,-1] for t in x.split(spec.lookup_batch)])
    else:
        pred = []
        for seq in x.tolist():
            m = Compact(mode)
            for token in seq:
                result = m.step(token)
            pred.append(result)
        pred = torch.tensor(pred)
    hits = int((pred==x[:,-gap-4]).sum())
    misses = int((pred<0).sum())
    assert hits+misses==spec.samples
    return gap,warm,mode,hits,spec.samples-hits-misses,misses


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    p = argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=cfg.experiment.single_workers)
    a = p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = [pool.submit(recall,g,w,m) for g in GAPS for w in (0,1)
                for m in ('4096',*MODES)]
        rows = [job.result() for job in jobs]
    with open('compact_recall.csv','w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('gap prefilled mode correct wrong miss'.split())
        out.writerows(rows)
