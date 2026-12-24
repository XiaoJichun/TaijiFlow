"""Paired ordinary-symbol retrieval with and without prior confirmation."""
from taijiflow.config import cfg
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import torch
from tools.lm.retrieval.dense_recall import fresh
from tools.lm.retrieval.credit_recall import recall

spec = cfg.recall
start = spec.prefill

MODES = ('renew', 'dense11', 'dense12', 'hybrid')


def score(job):
    torch.set_num_threads(cfg.experiment.threads)
    gap, seed = job
    counts = dict.fromkeys(product(('single','repeat','changed'), MODES), 0)
    for batch, x in enumerate(fresh(gap, seed)):
        for case in ('single','repeat','changed'):
            if case == 'repeat':
                x[:,start-spec.spacing:start-spec.spacing+4] = x[:,start:start+4].clone()
            if case == 'changed':
                x[:,start-spec.spacing+3] = (x[:,start-spec.spacing+3]+1)%65
            for mode in MODES:
                pred = recall(x, mode, batch == 0 and seed == spec.seeds.hybrid[0])
                hit = pred == x[:,start+3]
                assert (hit | (pred == -1)).all()
                counts[case,mode] += int(hit.sum())
    return [(gap, seed, *key, hits, spec.samples-hits) for key,hits in counts.items()]


if __name__ == '__main__':
    jobs = product(spec.gaps, spec.seeds.hybrid)
    with ProcessPoolExecutor(spec.workers.hybrid) as pool, open('hybrid_recall.csv','w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('gap seed case mode hits misses'.split())
        for result in pool.map(score,jobs):
            writer.writerows(result)
