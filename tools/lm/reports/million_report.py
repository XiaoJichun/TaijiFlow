"""Aggregate across initializations and titles, with paired win counts."""
import csv
from statistics import mean,stdev


def read(name):
    with open(name+'.csv') as f:
        return list(csv.DictReader(f))


def main():
    scores = read('million_results')
    runs = read('million_times')
    assert len(scores)==84 and len(runs)==12
    names = ('transformer','wide','short_wide','dilated')
    groups = [('shakespeare',),('bryant-stories','chesterton-thursday','milton-paradise'),
              ('burgess-busterbrown','edgeworth-parents','whitman-leaves')]
    for name in names:
        selected = [r for r in runs if r['model']==name]
        print(name,*[round(mean(float(r[k]) for r in selected),4)
                     for k in ('parameters','train_s','raw_ms','fixed1024_ms')])
    for group in groups:
        print(*group)
        def paired(name,metric):
            result = {(r['book'],int(r['seed'])):float(r[metric]) for r in scores
                      if r['model']==name and r['book'] in group}
            assert len(result)==len(group)*3
            return result
        for name in names:
            values = [mean(paired(name,key).values()) for key in ('raw','fixed1024','fixed3072')]
            result = paired(name,'fixed3072')
            seeds = [mean(result[b,s] for b in group) for s in range(3)]
            print(name,*[round(v,5) for v in values], 'sd',round(stdev(seeds),5),
                  'ppl',round(2**values[-1],4))
        for metric in ('raw','fixed3072'):
            result = paired('dilated',metric)
            print('dilated',metric,'wins vs transformer wide short_wide',
                  *[sum(result[k]<v for k,v in paired(m,metric).items()) for m in names[:3]])


if __name__=='__main__':
    main()
