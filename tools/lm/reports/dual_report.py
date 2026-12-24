import csv
from statistics import mean

with open('dual_results.csv') as f:
    rows = list(csv.DictReader(f))
assert len(rows)==84
for model in ('wide','transformer'):
    for length in ('1024','4096'):
        for source in (True,False):
            subset = [r for r in rows if r['model']==model and r['history']==length
                      and (r['book']=='shakespeare')==source]
            assert len(subset)==(3 if source else 18)
            print(model,length,'source' if source else 'transfer',
                  *[round(mean(float(r[k]) for r in subset),6)
                    for k in ('base','instant','fast','slow','dual','no_slow')],
                  'dual beats base / slow',
                  *[sum(float(r['dual'])<float(r[k]) for r in subset) for k in ('base','slow')])

with open('scalar_results.csv') as f:
    scalar = list(csv.DictReader(f))
assert len(scalar)==252
for model in ('wide','transformer'):
    for length in ('1024','4096'):
        for source in (True,False):
            subset = [r for r in scalar if r['model']==model and r['history']==length
                      and (r['book']=='shakespeare')==source]
            print('scalar',model,length,'source' if source else 'transfer',
                  *[round(mean(float(r['adjusted']) for r in subset if r['mode']==m),6)
                    for m in ('fast','slow','dual')],
                  'wins over base',
                  *[sum(float(r['adjusted'])<float(r['base']) for r in subset if r['mode']==m)
                    for m in ('fast','slow','dual')])
