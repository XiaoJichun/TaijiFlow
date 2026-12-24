"""Match every count on real data, report retained bytes and query cost."""
from pathlib import Path
import csv
import sys
from statistics import median
from time import perf_counter
from taijiflow.lm.memory.context import SharedHistory,ORDERS,LIMIT
from taijiflow.lm.memory.recent import Recent
from taijiflow.lm.data import corpus


def check(path):
    _,_,valid,test = corpus(path)
    for seq in (valid,test):
        caches = [Recent(n) for n in ORDERS]
        shared = SharedHistory()
        tokens = seq.tolist()
        for token,target in zip(tokens,tokens[1:]):
            counts = shared.read(token)
            for c,expected in zip(caches,counts):
                assert c.read(token)==expected
                c.observe(target)
    print('Full validation and test counts matched.')
    with open('history_cost.csv','w') as f:
        log = csv.writer(f,lineterminator='\n')
        log.writerow(['lengths','counts_us_per_token','retained_symbols'])
        for orders in ((4,),ORDERS,None):
            times = []
            for _ in range(3):
                caches = ([SharedHistory(orders)] if orders else
                          [SharedHistory((n,)) for n in ORDERS])
                start = perf_counter()
                for token in tokens:
                    for cache in caches:
                        cache.read(token)
                times.append((perf_counter()-start)*1e6/len(tokens))
            log.writerow(['+'.join(map(str,orders)) if orders else 'four_independent',
                          round(median(times),3),sum(len(c.history) for c in caches)])


if __name__=='__main__':
    check(Path(sys.argv[1]))
