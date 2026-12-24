"""Paired feedback trials on fresh streams."""
import csv
from collections import Counter, defaultdict
from statistics import median
from tools.retrieval.evaluation.active_eval import replay


def run(*,output='verify_summary.csv',methods=('active','verify'),seeds=range(300,310)):
    with open(output,'w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['scenario','method','group','step','correct','wrong','abstain','median_round_ms'])
        for scenario in ('simultaneous','staggered','stationary'):
            for method in methods:
                rows = defaultdict(Counter)
                times = []
                for seed in seeds:
                    for epoch,age,outcome,n,ms in replay(seed,method,scenario):
                        times.append(ms)
                        if age in (1,2,4):
                            rows['changed',age][outcome]+=1
                        if age is None and epoch in (17,20,32):
                            rows['stable',epoch][outcome]+=1
                for k,c in rows.items():
                    row = [scenario,method,*k,*[c[t] for t in ('correct','wrong','abstain')],round(median(times),3)]
                    writer.writerow(row)
                    print(*row,flush=True)
                f.flush()


if __name__=='__main__':
    run()
