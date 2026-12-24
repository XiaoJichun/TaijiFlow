"""Stress competition between many protected records using the legacy marker."""
from taijiflow.config import cfg
import torch
from tools.lm.retrieval.credit_recall import trial, recall

spec = cfg.recall

torch.set_num_threads(cfg.experiment.threads)
x, pre = trial(spec.gaps[-1])
prefix = pre[:,:spec.prefill//spec.busy_repeats].repeat(1,spec.busy_repeats)
for case in ('single','repeat'):
    if case == 'repeat':
        prefix[:,-spec.spacing:4-spec.spacing] = x[:,:4]
    data = torch.cat((prefix,x),1)
    for mode in ('renew','dense12','hybrid','lanes','local26'):
        pred = torch.cat([recall(t,mode,i==0) for i,t in enumerate(data.split(spec.lookup_batch))])
        hits = pred == x[:,3]
        assert (hits | (pred==-1)).all()
        print(case,mode,int(hits.sum()),len(x))
