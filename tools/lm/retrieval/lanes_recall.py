"""Paired gains and losses relative to Hybrid on unseen random streams."""
from taijiflow.config import cfg
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import torch
from tools.lm.retrieval.dense_recall import fresh
from tools.lm.retrieval.credit_recall import recall


spec = cfg.recall
start = spec.prefill

def score(job, modes=('hybrid','lanes','dense11','dense12'), check_seed=spec.seeds.lanes[0]):
    torch.set_num_threads(cfg.experiment.threads)
    gap, seed = job
    cases = ('single','repeat','changed')
    counts = {k:[0,0,0] for k in product(cases,modes)}
    for batch, x in enumerate(fresh(gap,seed)):
        for case in cases:
            if case == 'repeat':
                x[:,start-spec.spacing:start-spec.spacing+4] = x[:,start:start+4].clone()
            if case == 'changed':
                x[:,start-spec.spacing+3] = (x[:,start-spec.spacing+3]+1)%65
            for mode in modes:
                pred = recall(x,mode,batch==0 and seed==check_seed)
                hit = pred == x[:,start+3]
                assert (hit | (pred == -1)).all()
                if mode == modes[0]:
                    base = hit
                row = counts[case,mode]
                for i,mask in enumerate((hit,hit & ~base,base & ~hit)):
                    row[i] += int(mask.sum())
    return [(gap,seed,*k,*v) for k,v in counts.items()]


if __name__ == '__main__':
    jobs = product(spec.medium_gaps,spec.seeds.lanes)
    with ProcessPoolExecutor(spec.workers.medium) as pool, open('lanes_recall.csv','w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('gap seed case mode hits gained lost'.split())
        for rows in pool.map(score,jobs):
            writer.writerows(rows)
