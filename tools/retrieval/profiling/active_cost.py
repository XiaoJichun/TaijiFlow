"""Recheck a subset against saved counts and time complete feedback rounds."""
import csv
from tools.retrieval.evaluation.detail_csv import detail_csv
from collections import Counter
from statistics import median
from tools.retrieval.evaluation.active_eval import METHODS,replay


def run():
    with detail_csv('active_runs.csv') as f:
        ref = {(int(r['seed']),r['method'],r['group'],int(r['step'])):
               tuple(int(r[k]) for k in ('correct','wrong','abstain','feedback'))
               for r in csv.DictReader(f) if r['scenario']=='simultaneous'}
    with open('active_cost.csv','w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['method','median_ms_per_round'])
        for method in METHODS:
            timings = []
            for seed in range(200,205):
                totals = Counter()
                rounds = {}
                for epoch,age,result,n,elapsed in replay(seed,method,'simultaneous'):
                    rounds[epoch] = elapsed
                    if age is not None and age<1:
                        continue
                    key = (seed,method,'stable',epoch) if age is None else (seed,method,'changed',age)
                    totals[key,result] += 1
                    totals[key,'feedback'] += n
                for epoch in range(1,33):
                    for group in ('stable','changed'):
                        key = seed,method,group,epoch
                        if key in ref:
                            assert ref[key]==tuple(totals[key,k] for k in ('correct','wrong','abstain','feedback'))
                timings.extend(rounds.values())
            row = [method,round(median(timings),3)]
            out.writerow(row)
            print(row,flush=True)


if __name__=='__main__':
    run()
