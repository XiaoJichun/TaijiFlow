"""Compare paired endpoints and reproduce the two earlier controls."""
import csv
from statistics import mean


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    table = {(r['seed'],r['order'],r['mode'],int(r['stage']),r['evaluation']):r for r in rows}
    assert len(table)==len(rows)
    return table


def report():
    t = load('parameter_results.csv')
    assert len(t)==648
    avg = load('average_results.csv')
    assert len(avg)==360
    for key,row in avg.items():
        if key in t:
            assert key[2]=='shared' and t[key]==row
        else:
            t[key] = row
    for key,row in load('adaptive_merge.csv').items():
        if key[2]!='adaptive':
            assert abs(float(t[key]['combined'])-float(row['combined']))<1e-5
    for mode in ('replay','fixed','coordinate','shuffle','avg','avg_fixed'):
        groups = {k:[] for k in ('source','old','latest','all','forget')}
        wins = {'old':0,'latest':0}
        for (s,o,m,i,b),r in t.items():
            if m!=mode or i!=3:
                continue
            score = float(r['combined'])
            if b=='shakespeare':
                groups['source'].append(score)
                continue
            category = 'latest' if b==r['training'] else 'old'
            groups[category].append(score)
            groups['all'].append(score)
            wins[category] += score<float(t[s,o,'fixed',3,b]['combined'])
            if category=='old':
                first = t[s,o,'shared',1,b]
                if first['training']!=b:
                    first = t[s,o,m,2,b]
                assert first['training']==b
                groups['forget'].append(score-float(first['combined']))
        assert len(groups['forget'])==36 and len(groups['latest'])==18
        print(mode,{k:round(mean(v),6) for k,v in groups.items()},wins)


if __name__=='__main__':
    report()
