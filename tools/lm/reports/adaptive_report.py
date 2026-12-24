"""Paired stage metrics, including original baseline reproduction."""
import csv
from collections import Counter
from statistics import mean


def report():
    with open('adaptive_merge.csv') as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==504
    index = {(r['seed'],r['order'],r['mode'],int(r['stage']),r['evaluation']):r for r in rows}
    assert len(index)==len(rows)
    cyclic = ('123','231','312')
    with open('sequential_results.csv') as f:
        for r in csv.DictReader(f):
            if r['mode']=='replay':
                stage = int(r['stage'])
                key = (r['seed'],cyclic[int(r['rotation'])],'shared' if stage==1 else 'replay',
                       stage,r['evaluation'])
                assert abs(float(index[key]['combined'])-float(r['combined']))<1e-5
    for stage in (2,3):
        print('alpha',stage,Counter(r['alpha'] for r in rows if r['mode']=='adaptive'
             and int(r['stage'])==stage and r['evaluation']=='shakespeare'))
    for subset in ('all','cyclic','reverse'):
        print(subset)
        for mode in ('replay','fixed','adaptive'):
            metrics = {k:[] for k in ('old','latest','all','forget','source')}
            wins = {'old':0,'latest':0}
            for (seed,order,name,stage,book),r in index.items():
                if name!=mode or stage!=3:
                    continue
                if subset!='all' and (order in cyclic)!=(subset=='cyclic'):
                    continue
                score = float(r['combined'])
                if book=='shakespeare':
                    metrics['source'].append(score)
                    continue
                group = 'latest' if r['training']==book else 'old'
                metrics[group].append(score)
                metrics['all'].append(score)
                wins[group] += score<float(index[seed,order,'replay',3,book]['combined'])
                if group=='old':
                    first = index[seed,order,'shared',1,book]
                    if first['training']!=book:
                        first = index[seed,order,mode,2,book]
                    assert first['training']==book
                    metrics['forget'].append(score-float(first['combined']))
            print(mode,{k:round(mean(v),6) for k,v in metrics.items()},wins)


if __name__=='__main__':
    report()
