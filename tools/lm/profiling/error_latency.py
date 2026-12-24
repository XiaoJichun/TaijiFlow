"""Paired CPU correction overhead, excluding frozen network inference."""
from taijiflow.config import cfg
from pathlib import Path
from statistics import median
import sys
from timeit import timeit
import torch
from taijiflow.lm.models.checkpoints import load
from taijiflow.lm.data import corpus
from taijiflow.lm.experiments.metrics import batch
from taijiflow.lm.memory.addressed import FeedbackStream
import csv

torch.set_num_threads(cfg.experiment.threads)
chars,_,_,test = corpus(Path(sys.argv[1]))
net = load(Path(sys.argv[2]),'wide',chars,0)
x,_,z = batch(net,test[:4097],4096)
pairs = list(zip(z[0].unbind(),x[0].tolist()))
with open('error_results.csv') as f:
    r = next(r for r in csv.DictReader(f) if r['mode']=='bounded28' and r['model']=='wide' and r['seed']=='0')
slow,w,s,a,b,c,d = map(float,[r[k] for k in 'slow weak strong weak_high weak_low strong_high strong_low'.split()])

with open('smooth_results.csv') as f:
    row = next(r for r in csv.DictReader(f) if r['model']=='wide' and r['seed']=='0')
coeff = [float(row[k]) for k in ('weak_offset','weak_slope','strong_offset','strong_slope')]


def bench(mode):
    if mode=='smooth':
        stream = FeedbackStream(65,9360,slow,0.,compact='bounded28',smooth_params=coeff)
    elif mode=='gated':
        stream = FeedbackStream(65,9360,slow,a,compact='bounded28',strong_bonus=c,low_bonuses=(b,d))
    else:
        stream = FeedbackStream(65,9360,slow,w,compact='bounded28',strong_bonus=s)
    for logits,token in pairs:
        stream.step(logits,token)


modes = ['split','gated','smooth']
times = {mode:[] for mode in modes}
for i in range(10):
    for mode in modes[i%3:]+modes[:i%3]:
        t = timeit(lambda:bench(mode),number=1)
        if i:
            times[mode].append(t*1e6/len(pairs))
print({k:median(v) for k,v in times.items()})
