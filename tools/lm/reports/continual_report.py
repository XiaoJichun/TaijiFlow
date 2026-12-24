"""Aggregate final BPC and peak-to-final forgetting across cyclic curricula."""
from taijiflow.config import cfg
import argparse
import csv
from statistics import mean
from pathlib import Path

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,default=Path(cfg.experiment.folders.continual))
    folder = p.parse_args().folder
    rows = []
    for model in ('pair','mamba'):
        for i in range(3):
            with (folder/f'{model}-{i}.csv').open() as f:
                batch = list(csv.DictReader(f))
                assert len(batch)==88
                rows.extend(batch)
    with open('continual_stages.csv','w') as f:
        out = csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
    with open('book_routes.csv') as f:
        routes = list(csv.DictReader(f))
    with open('continual_results.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['model','method','original','change','new_mean','new_gain','forgetting','switch'])
        for model in ('pair','mamba'):
            for method in ('base','full','replay','dual','shared','explicit','auto','mixture','bigram'):
                stats = []
                for i in range(3):
                    sub = [r for r in rows if r['model']==model and int(r['run'])==i]
                    first = {r['added']:int(r['stage']) for r in sub if r['stage']!='0'}
                    base = {r['domain']:float(r['bpc']) for r in sub if r['stage']=='0'}
                    values = {(r['domain'],int(r['stage'])):float(r['bpc']) for r in sub
                              if r['method']==method}
                    extra = {r['domain']:float(r['bpc']) for r in routes if r['kind']==model
                             and int(r['run'])==i and r['method']==method}
                    if method=='base':
                        final = base
                    elif method=='bigram':
                        final = extra
                    else:
                        final = {d:values[d,3] for d in base}
                    if extra:
                        for d in base:
                            assert abs(final[d]-extra[d])<1e-6, (method,d)
                    change = final['shakespeare']-base['shakespeare']
                    gain = mean(base[d]-final[d] for d in first)
                    row = [final['shakespeare'],change,mean(final[d] for d in first),gain]
                    if method not in ('base','bigram'):
                        row.append(mean(final[d]-min(values[d,t] for t in range(s,4))
                                        for d,s in first.items() if s<3))
                    else:
                        row.append(None)
                    row.append(extra.get('switch'))
                    stats.append(row)
                summary = [model,method,*['' if col[0] is None else round(mean(col),6)
                                           for col in zip(*stats)]]
                out.writerow(summary)
                print(*summary)
