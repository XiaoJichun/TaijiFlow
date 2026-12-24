"""Separate the effects of denser packing and selective decay."""
from taijiflow.config import cfg
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from tools.lm.retrieval.lanes_recall import score

spec = cfg.recall

if __name__ == '__main__':
    jobs = product(spec.medium_gaps,spec.seeds.local26)
    run = partial(score,modes=('hybrid','lanes','fixed26','local26'),check_seed=spec.seeds.local26[0])
    with ProcessPoolExecutor(spec.workers.medium) as pool, open('local26_recall.csv','w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('gap seed case mode hits gained lost'.split())
        for rows in pool.map(run,jobs):
            writer.writerows(rows)
