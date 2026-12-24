import csv
from statistics import mean
with open('fast_results.csv') as f:
    rows = list(csv.DictReader(f))
with open('fast_summary.csv','w') as f:
    wr = csv.writer(f,lineterminator='\n')
    wr.writerow('model,mode,source,old_bpc,fast_bpc,route_accuracy,first,stable'.split(','))
    for kind in ('pair','mamba'):
        for mode in ('dual','mixture'):
            batch = [r for r in rows if r['model']==kind and r['mode']==mode]
            assert len(batch)==15
            for name in ('shakespeare','new','switch'):
                group = [r for r in batch if (r['source'] if r['source'] in ('shakespeare','switch') else 'new')==name]
                keys = ['old_bpc','fast_bpc','route_acc','first_acc','stable_acc']
                vals = [round(mean(float(r[k]) for r in group),6) if group[0][k] else '' for k in keys]
                wr.writerow([kind,mode,name,*vals])
                print(kind,mode,name,*vals)
