"""Aggregate paired books and seeds with equal weight."""
import csv
from statistics import mean


def report():
    with open('replay_results.csv') as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==84
    for kind in ('wide','transformer'):
        for source in (True,False):
            def values(arm,key):
                return {(r['book'],r['seed']):float(r[key]) for r in rows
                        if r['model']==kind and r['arm']==arm and (r['book']=='shakespeare')==source}
            for arm in ('source','mixed'):
                a = values(arm,'adaptive')
                assert len(a)==(3 if source else 18)
                print(kind,'Shakespeare' if source else 'other',arm,
                      *[round(mean(values(arm,k).values()),6) for k in ('raw','fixed','adaptive')],
                      'adaptive wins',sum(a[i]<v for i,v in values(arm,'fixed').items()))
            for k in ('raw','fixed','adaptive'):
                mixed = values('mixed',k)
                print(k,'mixed wins',sum(mixed[i]<v for i,v in values('source',k).items()))


if __name__=='__main__':
    report()
    with open('replay_guard.csv') as f:
        guarded = list(csv.DictReader(f))
    assert len(guarded)==42
    for model in ('wide','transformer'):
        for domain in ('source','other'):
            subset = [r for r in guarded if r['model']==model and
                      (r['book']=='shakespeare')==(domain=='source')]
            print(model,domain,'original mixed combined',
                  *[round(mean(float(r[k]) for r in subset),6)
                    for k in ('original','mixed','combined')])
