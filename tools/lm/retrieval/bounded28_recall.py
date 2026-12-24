"""Paired test of bounded protection against selective decay."""
from taijiflow.config import cfg
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from tools.lm.retrieval.lanes_recall import score

spec = cfg.recall

if __name__ == '__main__':
    jobs = product(spec.long_gaps,spec.seeds.bounded28)
    run = partial(score,modes=('hybrid','local26','bounded28'),check_seed=spec.seeds.bounded28[0])
    with ProcessPoolExecutor(spec.workers.long) as pool, open('bounded28_recall.csv','w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('gap seed case mode hits gained lost'.split())
        for rows in pool.map(run,jobs):
            writer.writerows(rows)
