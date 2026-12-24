"""Equal-weight book and seed means, excluding Shakespeare controls."""
import csv
from statistics import mean


def report(path,confirm):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    metrics = ['raw','fixed','squared','adaptive']
    if confirm:
        metrics += ['fixed_ms','adaptive_ms']
    print(path,*metrics,'adaptive_wins')
    for kind in ('transformer','wide','short_wide'):
        for window in ('1024','3072'):
            selected = [r for r in rows if r['model']==kind and r['history']==window]
            for book in ['transfer']+sorted({r['book'] for r in selected}):
                sample = [r for r in selected if (r['book']!='shakespeare' if book=='transfer' else r['book']==book)]
                assert len(sample)==(9 if book=='transfer' else 3)
                print(kind,window,book,*[round(mean(float(r[k]) for r in sample),5)
                                        for k in metrics],
                      sum(float(r['adaptive'])<float(r['fixed']) for r in sample))


if __name__=='__main__':
    report('transfer_results.csv',False)
    report('transfer_confirm.csv',True)
