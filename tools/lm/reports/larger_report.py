"""Aggregate paired seeds before counting block wins."""
import csv
from statistics import mean,stdev


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def report():
    rows = read('larger_results.csv')
    pieces = read('larger_blocks.csv')
    assert len(rows)==18 and len(pieces)==18*54
    for window in ('512','1024'):
        scores = {}
        for name in ('transformer','wide','short_wide'):
            selected = [r for r in rows if r['window']==window and r['model']==name]
            assert sorted(int(r['seed']) for r in selected)==[0,1,2]
            def values(k):
                return [float(r[k]) for r in selected]
            summary = [round(mean(values(k)),5) for k in
                       ('train_s','raw_bpc','memory_bpc','raw_ms','memory_ms')]
            print(window,name,*summary,'memory BPC sd',round(stdev(values('memory_bpc')),5),
                  'ppl',round(2**mean(values('memory_bpc')),4))
            for key in ('raw_bpc','memory_bpc'):
                matched = [r for r in pieces if r['model']==name and r['window']==window]
                data = [mean(float(r[key]) for r in matched if int(r['block'])==i)
                        for i in range(54)]
                assert abs(mean(data)-mean(values(key)))<1e-5
                scores[name,key] = data
        for left,right in [('wide','transformer'),('short_wide','transformer'),('short_wide','wide')]:
            print(left,'vs',right,'blocks won raw / enhanced',
                  *[sum(a<b for a,b in zip(scores[left,k],scores[right,k]))
                    for k in ('raw_bpc','memory_bpc')])


if __name__=='__main__':
    report()
