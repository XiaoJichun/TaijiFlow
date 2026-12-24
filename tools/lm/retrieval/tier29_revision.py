"""Two identical old answers, followed by a single correction."""
from taijiflow.config import cfg
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import torch
from tools.lm.retrieval.dense_recall import fresh
from tools.lm.retrieval.credit_recall import recall


spec = cfg.recall
start = spec.prefill

def score(job):
    torch.set_num_threads(cfg.experiment.threads)
    gap,seed = job
    modes = ('bounded28','fixed29','tier29')
    hits = dict.fromkeys(modes,0)
    for batch,x in enumerate(fresh(gap,seed)):
        prior = x[:,start:start+4].clone()
        prior[:,3] = (prior[:,3]+1)%65
        for pos in (start-2*spec.spacing,start-spec.spacing):
            x[:,pos:pos+4] = prior
        for mode in modes:
            result = recall(x,mode,batch==0 and seed==spec.seeds.revision[0])
            correct = result == x[:,start+3]
            assert (correct | (result==-1)).all()
            hits[mode] += int(correct.sum())
    return [(gap,seed,m,n,spec.samples-n) for m,n in hits.items()]


if __name__ == '__main__':
    jobs = product(spec.revision_gaps,spec.seeds.revision)
    with ProcessPoolExecutor(spec.workers.long) as pool, open('tier29_revision.csv','w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('gap seed mode hits misses'.split())
        for rows in pool.map(score,jobs):
            writer.writerows(rows)
