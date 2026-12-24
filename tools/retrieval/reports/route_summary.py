"""Summarize independent evaluations from route_check.py."""
import csv
from statistics import median

with open('routing_results.csv') as f:
    rows = list(csv.DictReader(f))
for kind in sorted({r['model'] for r in rows}):
    subset = [r for r in rows if r['model']==kind]
    print(kind)
    for n,split in [('8','all'), ('32','all'), ('8','unseen')]:
        group = [r for r in subset if r['test']==split and r['n']==n]
        assert sorted(int(r['seed']) for r in group)==[0,1,2]
        hits = sum(int(r['hits']) for r in group)
        total = sum(int(r['total']) for r in group)
        print(f"  {n} {split}: {hits}/{total}, {100*hits/total:.4f}%",end='')
        if n=='32':
            print(' cache',group[0]['cache_B'],'B, ms',median(float(r['batch128_ms']) for r in group),end='')
        print()
