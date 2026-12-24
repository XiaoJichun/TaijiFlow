"""Reproduce old controls before aggregating new paired trials."""
import csv
from statistics import mean


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


previous = {(r['gap'],r['mode']):r['correct'] for r in read('credit_recall.csv') if r['case']=='single'}
rows = read('dense_recall.csv')
assert len(rows)==100
for r in rows:
    key = r['gap'],r['mode']
    if r['seed']=='0' and key in previous:
        assert previous[key]==r['correct']
for m in ('direct','pair','renew','dense11','dense12'):
    print(m,*[sum(int(r['correct']) for r in rows if r['mode']==m and r['seed']!='0'
                  and int(r['gap'])==g) for g in (128,1024,4096,16384)])
actual = read('dense_results.csv')
assert len(actual)==168
for model in ('wide','transformer'):
    for mode in ('direct','pair','dense11','dense12'):
        data = [r for r in actual if r['model']==model and r['capacity']==mode]
        print(model,mode,*[round(mean(float(r['adjusted']) for r in data
                                if (r['book']=='shakespeare')==source),7) for source in (True,False)])
