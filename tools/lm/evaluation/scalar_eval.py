"""Validation-only logit calibration using one or two signed scalar gains."""
from taijiflow.config import cfg
import argparse
import csv
from pathlib import Path
import torch
from taijiflow.lm.training.calibration import calibrate
from taijiflow.lm.experiments.metrics import batch
from taijiflow.lm.memory.dual_state import signals
from taijiflow.lm.models.checkpoints import load
from taijiflow.lm.data import corpus
from taijiflow.lm.experiments.metrics import bits
from taijiflow.lm.experiments.million_eval import texts

MODES = {'fast':(cfg.memory.fast_half_life,), 'slow':(cfg.memory.slow_half_life,), 'dual':(cfg.memory.fast_half_life,cfg.memory.slow_half_life)}


def run(path,archive,folder,kind,seed):
    torch.set_num_threads(cfg.experiment.threads)
    chars,_,val,test = corpus(path)
    net = load(folder,kind,chars,seed)
    x,y,base = batch(net,val,cfg.memory.feedback_reset)
    states = signals(x,base)
    weights = {name:calibrate(base,y,states,c) for name,c in MODES.items()}
    rows = []
    for book,data in texts(chars,test,archive):
        x,y,base = batch(net,data,cfg.memory.feedback_reset)
        for n in (cfg.model.large.context,cfg.memory.feedback_reset):
            p = base.view(-1,n,base.size(-1))
            t = y.view(-1,n)
            states = signals(x.view(-1,n),p)
            for name,c in MODES.items():
                g = weights[name]
                scores = p+sum(gain*states[k] for gain,k in zip(g,c))
                rows.append([kind,seed,book,n,name,*[float(g[c.index(k)]) if k in c else 0. for k in (cfg.memory.fast_half_life,cfg.memory.slow_half_life)],
                             round(bits(p,t),7),round(bits(scores,t),7)])
    print(kind,seed,weights,flush=True)
    return rows


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    p = argparse.ArgumentParser()
    for name in ('data','archive','folder'):
        p.add_argument(name,type=Path)
    p.add_argument('--workers',type=int,default=cfg.experiment.single_workers)
    a = p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = [pool.submit(run,a.data,a.archive,a.folder,k,s)
                for k in cfg.experiment.models for s in cfg.experiment.seeds]
        results = [row for job in jobs for row in job.result()]
    with open('scalar_results.csv','w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('model seed book history mode fast_gain slow_gain base adjusted'.split())
        writer.writerows(results)
