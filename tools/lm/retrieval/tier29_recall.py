"""Paired finite retention test using Bounded28 as reference."""
from taijiflow.config import cfg
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from tools.lm.retrieval.lanes_recall import score

spec = cfg.recall

if __name__ == '__main__':
    jobs = product(spec.long_gaps,spec.seeds.tier29)
    run = partial(score,modes=('bounded28','fixed29','tier29'),check_seed=spec.seeds.tier29[0])
    with ProcessPoolExecutor(spec.workers.long) as pool, open('tier29_recall.csv','w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('gap seed case mode hits gained lost'.split())
        for rows in pool.map(run,jobs):
            writer.writerows(rows)
