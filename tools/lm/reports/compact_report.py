import csv
from statistics import mean

with open('compact_results.csv') as f:
    rows = list(csv.DictReader(f))
assert len(rows)==168
for model in ('wide','transformer'):
    for src in (True,False):
        chosen = [r for r in rows if r['model']==model and (r['book']=='shakespeare')==src]
        base = {(r['book'],r['seed']):float(r['adjusted']) for r in chosen if r['capacity']=='4096'}
        for mode in ('4096','direct','pair','protected'):
            data = [r for r in chosen if r['capacity']==mode]
            assert len(data)==(3 if src else 18)
            print(model,'source' if src else 'transfer',mode,
                  round(mean(float(r['adjusted']) for r in data),7),
                  sum(float(r['adjusted'])<base[r['book'],r['seed']] for r in data))
