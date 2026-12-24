import csv
from statistics import mean, stdev
from collections import defaultdict

groups = defaultdict(list)
with open('results.csv') as f:
    for row in csv.DictReader(f):
        groups[row['model'],row['test'],row['records']].append(row)
assert len(groups)==30
with open('summary.csv','w') as f:
    w = csv.writer(f,lineterminator='\n')
    w.writerow(['model','test','records','params','acc_pct','sd_pct','first_pct','last_pct'])
    for key, rows in sorted(groups.items()):
        assert sorted(r['seed'] for r in rows)==['0','1','2']
        acc = [100*float(r['accuracy']) for r in rows]
        metrics = [mean(acc),stdev(acc)]+[mean(100*float(r[k]) for r in rows)
                                            for k in ('first','last')]
        w.writerow([*key,rows[0]['parameters'],*(round(m,4) for m in metrics)])
