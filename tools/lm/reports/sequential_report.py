"""Compare paired changes across all three cyclic learning orders."""
import csv
from statistics import mean


def summarize(rows,key='combined'):
    lookup = {(r['seed'],r['rotation'],r['mode'],int(r['stage']),r['evaluation']):r
              for r in rows}
    assert len(lookup)==len(rows)==324
    for s in range(3):
        for r in range(3):
            for k in lookup:
                if k[:4]==(str(s),str(r),'sequential',1):
                    for alt in ('replay','merge'):
                        assert lookup[k][key]==lookup[(*k[:2],alt,1,k[-1])][key]
    results = {}
    for mode in ('sequential','replay','merge'):
        scores = {k:[] for k in ('source','old','latest','all','forget','on_learning')}
        for (s,r,m,t,book),row in lookup.items():
            if mode!=m:
                continue
            value = float(row[key])
            if row['training']==book:
                scores['on_learning'].append(value)
            if t!=3:
                continue
            if book=='shakespeare':
                scores['source'].append(value)
                continue
            scores['all'].append(value)
            if row['training']==book:
                scores['latest'].append(value)
            else:
                scores['old'].append(value)
                first = next(lookup[s,r,m,i,book] for i in (1,2)
                             if lookup[s,r,m,i,book]['training']==book)
                scores['forget'].append(value-float(first[key]))
        assert len(scores['forget'])==18 and len(scores['all'])==27
        results[mode] = scores
        print(key,mode,{k:round(mean(v),6) for k,v in scores.items()})
    for alt in ('replay','merge'):
        for name in results[alt]:
            pairs = list(zip(results[alt][name],results['sequential'][name]))
            print(alt,name,sum(a<b for a,b in pairs),'/',len(pairs))


if __name__=='__main__':
    with open('sequential_results.csv') as f:
        rows = list(csv.DictReader(f))
    with open('merge_results.csv') as f:
        rows.extend(csv.DictReader(f))
    for key in ('base','head','combined'):
        summarize(rows,key)
