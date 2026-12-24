import csv
from statistics import mean

with open('addressed_results.csv') as f:
    rows = list(csv.DictReader(f))
assert len(rows)==168
for kind in ('wide','transformer'):
    for source in (True,False):
        for n,t in ((64,1),(512,0),(512,1),(4096,1)):
            sample = [r for r in rows if r['model']==kind and (r['book']=='shakespeare')==source
                      and int(r['capacity'])==n and int(r['tagged'])==t]
            assert len(sample)==(3 if source else 18)
            print(kind,'source' if source else 'transfer',n,t,
                  *[round(mean(float(r[k]) for r in sample),6)
                    for k in ('raw','slow','adjusted','bonus')],
                  sum(float(r['adjusted'])<float(r['slow']) for r in sample))
