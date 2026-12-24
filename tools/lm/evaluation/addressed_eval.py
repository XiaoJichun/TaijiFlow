"""Fit a single match bonus on Shakespeare validation, then freeze it."""
from taijiflow.config import cfg
import argparse
import csv
from pathlib import Path
import torch
from taijiflow.lm.training.calibration import bonus
from taijiflow.lm.memory.addressed import lookup,correct
from taijiflow.lm.memory.compact_address import MODES,DENSE,compact_lookup
from taijiflow.lm.experiments.metrics import bits
from taijiflow.lm.experiments.million_eval import texts
from taijiflow.lm.memory.dual_state import signals
from taijiflow.lm.models.checkpoints import load
from taijiflow.lm.data import corpus
from taijiflow.lm.experiments.metrics import batch
from taijiflow.lm.training.calibration import calibrate

CONFIGS = ((64,True),(512,False),(512,True),(4096,True))


def run(path,archive,folder,kind,seed,compact=False,dense=False):
    torch.set_num_threads(cfg.experiment.threads)
    chars,_,val,test = corpus(path)
    net = load(folder,kind,chars,seed)
    x,y,z = batch(net,val,cfg.memory.feedback_reset)
    s = signals(x,z)
    gain = calibrate(z,y,s,(cfg.memory.slow_half_life,))[0].item()
    base = z+gain*s[cfg.memory.slow_half_life]
    configs = ((4096,True),*((m,True) for m in MODES)) if compact else CONFIGS
    if dense:
        configs = [(m,True) for m in ("direct","pair",*DENSE)]
    def retrieve(tokens,n,t):
        if isinstance(n,str):
            assert len(chars)==65
            return compact_lookup(tokens,n)
        return lookup(tokens,len(chars),n,t)
    gains = {(n,t):bonus(base,retrieve(x,n,t),y) for n,t in configs}
    rows = []
    for book,data in texts(chars,test,archive):
        x,y,z = batch(net,data,cfg.memory.feedback_reset)
        base = z+gain*signals(x,z)[cfg.memory.slow_half_life]
        for (n,t),g in gains.items():
            ids = retrieve(x,n,t)
            scores = correct(base,ids,g)
            rows.append([kind,seed,book,n,int(t),gain,g,int((ids>=0).sum()),y.numel(),
                         bits(z,y),bits(base,y),bits(scores,y)])
    print(kind,seed,gains,flush=True)
    return rows


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    p = argparse.ArgumentParser()
    for name in ('data','archive','folder'):
        p.add_argument(name,type=Path)
    p.add_argument('--workers',type=int,default=cfg.experiment.single_workers)
    p.add_argument('--compact',action='store_true')
    p.add_argument("--dense",action="store_true")
    a = p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = [pool.submit(run,a.data,a.archive,a.folder,k,s,a.compact,a.dense)
                for k in cfg.experiment.models for s in cfg.experiment.seeds]
        rows = [row for job in jobs for row in job.result()]
    with open("dense_results.csv" if a.dense else 'compact_results.csv' if a.compact else 'addressed_results.csv','w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('model seed book capacity tagged slow_gain bonus matches count raw slow adjusted'.split())
        w.writerows(rows)
