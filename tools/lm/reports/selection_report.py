"""Compare matched end-of-stream scores, using earlier reservoir results."""
from statistics import mean
from tools.lm.reports.parameter_report import load


def report(confirm=False):
    print('confirm' if confirm else 'initial')
    if confirm:
        t = load('selection_confirm.csv')
        assert len(t)==504
        modes = ('fixed','balanced','representative')
    else:
        t = load('selection_results.csv')
        assert len(t)==648
        modes = ('fixed','balanced','coverage','hard','representative')
        for key,row in load('adaptive_merge.csv').items():
            if key[2]=='shared':
                assert t[key]['combined']==row['combined']
            if key[2]=='fixed':
                t[key] = row
    for mode in modes:
        scores = {k:[] for k in ('source','old','latest','all','forget')}
        wins = {'old':0,'latest':0}
        paired = {}
        for (s,o,m,i,b),r in t.items():
            if i!=3 or m!=mode:
                continue
            value = float(r['combined'])
            if b=='shakespeare':
                scores['source'].append(value)
                continue
            group = 'latest' if r['training']==b else 'old'
            scores[group].append(value)
            scores['all'].append(value)
            diff = value-float(t[s,o,'fixed',3,b]['combined'])
            wins[group] += diff<0
            paired.setdefault((s,o),[]).append(diff)
            if group=='old':
                first = t[s,o,'shared',1,b]
                if first['training']!=b:
                    first = t[s,o,m,2,b]
                assert first['training']==b
                scores['forget'].append(value-float(first['combined']))
        assert len(scores['forget'])==36 and len(scores['latest'])==18
        print(mode,{k:round(mean(v),6) for k,v in scores.items()},wins,
              'paths won',sum(mean(v)<0 for v in paired.values()))


if __name__=='__main__':
    report()
    report(True)
