"""Report alias identification separately from abstention and answer errors."""
import csv
from tools.retrieval.evaluation.detail_csv import detail_csv
from collections import Counter,defaultdict


def run():
    groups = defaultdict(Counter)
    with detail_csv('dynamic_alias.csv') as f:
        for row in csv.DictReader(f):
            s = groups[tuple(row[k] for k in ('labels','cities','budget','method'))]
            for k in ('labels','feedback','resolved','queries','correct','wrong'):
                s[k] += int(row[k])
    assert len(groups)==108
    with open('dynamic_summary.csv','w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['labels','cities','budget','method','mean_feedback','resolved','aliases',
                      'correct','wrong','abstentions','queries','coverage'])
        for key,s in sorted(groups.items()):
            assert s['correct']==12*s['resolved'] and not s['wrong']
            row = [*key,round(s['feedback']/s['labels'],4),s['resolved'],s['labels'],
                   s['correct'],s['wrong'],s['queries']-s['correct']-s['wrong'],s['queries'],
                   round(s['resolved']/s['labels'],6)]
            out.writerow(row)
            if key[0]=='16' and (key[1]=='4' or key[2]=='4'):
                print(*row)
    totals = defaultdict(Counter)
    with open('dynamic_updates.csv') as f:
        for row in csv.DictReader(f):
            totals[row['model'],row['case']].update({k:int(row[k]) for k in ('correct','queries')})
    for key,s in totals.items():
        print(*key,s['correct'],s['queries'])


if __name__=='__main__':
    run()
