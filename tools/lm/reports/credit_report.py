import csv
from statistics import mean


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


old = {(r['model'],r['seed'],r['book']):float(r['adjusted'])
       for r in rows('compact_results.csv') if r['capacity']=='pair'}
for mode in ('credit','renew'):
    print(mode)
    data = rows(mode+'_results.csv')
    assert len(data)==len(old)==42
    for r in data:
        assert abs(float(r['pair'])-old[r['model'],r['seed'],r['book']])<1e-6
    for model in ('wide','transformer'):
        for source in (True,False):
            group = [r for r in data if r['model']==model and (r['book']=='shakespeare')==source]
            print(model,'source' if source else 'transfer',
                  *[round(mean(float(r[k]) for r in group),7) for k in ('pair','credit','split')],
                  'wins',sum(float(r['split'])<float(r['pair']) for r in group))
    
base = {(r['gap'],r['mode']):r['correct'] for r in rows('compact_recall.csv') if r['prefilled']=='1'}
results = rows('credit_recall.csv')
assert len(results)==100
for r in results:
    if r['case']=='single' and r['mode'] not in ('credit','renew'):
        assert base[r['gap'],r['mode']]==r['correct']
for case in ('single','repeat','changed','busy-single','busy-repeat'):
    for gap in (128,1024,4096,16384):
        print(case,gap,*[r['correct'] for r in results if r['case']==case and int(r['gap'])==gap])
