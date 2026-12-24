"""Fresh unmarked one-shot targets, plus matched earlier controls."""
from taijiflow.config import cfg
import csv
import argparse
import torch
from tools.lm.retrieval.compact_recall import trial,GAPS
from tools.lm.retrieval.credit_recall import recall
from taijiflow.lm.memory.compact_address import DENSE

spec = cfg.recall
start = spec.prefill

MODES = ('direct','pair','renew',*DENSE)


def fresh(gap,seed):
    rng = torch.Generator().manual_seed(seed+gap)
    count = 0
    while count<spec.samples:
        data = torch.randint(65,(spec.generator_batch,start+gap+7),generator=rng)
        data[:,-3:] = data[:,start:start+3].clone()
        keys = (data[:,:-2]*65+data[:,1:-1])*65+data[:,2:]
        valid = (keys==keys[:,-1:]).sum(1)==2
        kept = data[valid][:spec.samples-count]
        count += len(kept)
        if len(kept):
            yield kept


def score(gap,seed):
    torch.set_num_threads(cfg.experiment.threads)
    if seed==0:
        x,pre = trial(gap)
        batches = torch.cat((pre,x),1).split(spec.lookup_batch)
    else:
        batches = fresh(gap,seed)
    hits = {k:0 for k in MODES}
    count = 0
    for batch in batches:
        for mode in MODES:
            pred = recall(batch,mode,check=count==0 and seed in (0,spec.seeds.dense[0]))
            ok = pred==batch[:,start+3]
            assert (ok | (pred==-1)).all()
            hits[mode] += int(ok.sum())
        count += len(batch)
    assert count==spec.samples
    print(gap,seed,hits,flush=True)
    return [[gap,seed,m,v,count-v] for m,v in hits.items()]


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    p = argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=cfg.experiment.single_workers)
    a = p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = [pool.submit(score,g,s) for s in (0,*spec.seeds.dense) for g in GAPS]
        rows = [r for job in jobs for r in job.result()]
    with open('dense_recall.csv','w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('gap seed mode correct miss'.split())
        w.writerows(rows)
