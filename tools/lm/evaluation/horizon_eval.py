"""Change only the successor memory horizon, preserving partial final segments."""
from taijiflow.config import cfg
import csv
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import torch
from taijiflow.lm.memory.batch import retrieve
from taijiflow.lm.models.checkpoints import load
from taijiflow.lm.experiments.metrics import batch, bits
from taijiflow.lm.training.calibration import calibrate, bonus
from taijiflow.lm.memory.dual_state import signals
from taijiflow.lm.data import corpus
from taijiflow.lm.experiments.million_eval import texts
from taijiflow.lm.memory.addressed import correct

SETTINGS = [('local26',cfg.memory.feedback_reset)] + [(k,cfg.memory.memory_reset) for k in ('fixed26','local26','bounded28')]


def run(job):
    path,archive,folder,kind,seed,settings = job
    torch.set_num_threads(cfg.experiment.threads)
    chars,_,val,test = corpus(path)
    net = load(folder,kind,chars,seed)
    rows, gains = [], {}
    for name,data in [('validation',val),*texts(chars,test,archive)]:
        x,y,z = batch(net,data,cfg.memory.feedback_reset)
        states = signals(x,z)
        if name == 'validation':
            slow = calibrate(z,y,states,(cfg.memory.slow_half_life,))[0].item()
        base = z+slow*states[cfg.memory.slow_half_life]
        for mode,n in settings:
            ids,strong = retrieve(x,mode,n)
            weak_ids = ids.masked_fill(strong,-1)
            strong_ids = ids.masked_fill(~strong,-1)
            if name == 'validation':
                gains[mode,n] = (bonus(base,weak_ids,y),bonus(base,strong_ids,y))
                continue
            weak,high = gains[mode,n]
            scores = correct(correct(base,weak_ids,weak),strong_ids,high)
            rows.append([kind,seed,name,mode,n,y.numel(),int((ids>=0).sum()),
                         int(strong.sum()),int((ids==y).sum()),weak,high,bits(scores,y)])
    return rows


if __name__ == '__main__':
    paths = tuple(map(Path,sys.argv[1:4]))
    tier = '--tier29' in sys.argv[4:]
    settings = [(k,cfg.memory.memory_reset) for k in ('bounded28','fixed29','tier29')] if tier else SETTINGS
    output = 'tier29_results.csv' if tier else 'horizon_results.csv'
    jobs = [(*paths,k,s,settings) for k in cfg.experiment.models for s in cfg.experiment.seeds]
    with ProcessPoolExecutor(6) as pool, open(output,'w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('model seed book mode horizon tokens hits strong correct weak_gain strong_gain bpc'.split())
        for rows in pool.map(run,jobs):
            w.writerows(rows)
