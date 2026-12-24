"""Separate the benefit of protecting records from trusting repeated matches."""
from taijiflow.config import cfg
import argparse
import csv
from pathlib import Path
import torch
from taijiflow.lm.memory.compact_address import CONFIRMABLE, compact_lookup
from taijiflow.lm.memory.batch import matches
from taijiflow.lm.models.checkpoints import load
from taijiflow.lm.experiments.metrics import batch, bits
from taijiflow.lm.training.calibration import calibrate, bonus
from taijiflow.lm.memory.dual_state import signals
from taijiflow.lm.data import corpus
from taijiflow.lm.experiments.million_eval import texts
from taijiflow.lm.memory.addressed import correct


def variants(x,mode,z):
    ids,confirmed = matches(x,mode,z)
    return (compact_lookup(x,'pair'),ids,ids.masked_fill(confirmed,-1),
            ids.masked_fill(~confirmed,-1))


def run(path,archive,folder,kind,seed,mode):
    torch.set_num_threads(cfg.experiment.threads)
    chars,_,val,test = corpus(path)
    net = load(folder,kind,chars,seed)
    x,y,z = batch(net,val,cfg.memory.feedback_reset)
    s = signals(x,z)
    gain = calibrate(z,y,s,(cfg.memory.slow_half_life,))[0].item()
    base = z+gain*s[cfg.memory.slow_half_life]
    gains = [bonus(base,ids,y) for ids in variants(x,mode,z)]
    rows = []
    for book,data in texts(chars,test,archive):
        x,y,z = batch(net,data,cfg.memory.feedback_reset)
        base = z+gain*signals(x,z)[cfg.memory.slow_half_life]
        pair,credit,weak,strong = variants(x,mode,z)
        pred = (correct(base,pair,gains[0]),correct(base,credit,gains[1]),
                correct(correct(base,weak,gains[2]),strong,gains[3]))
        rows.append([kind,seed,book,gain,*gains,int((strong>=0).sum()),*[bits(p,y) for p in pred]])
    print(kind,seed,gains,flush=True)
    return rows


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    parser = argparse.ArgumentParser()
    for name in ('data','archive','folder'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--workers',type=int,default=cfg.experiment.single_workers)
    parser.add_argument('--mode',choices=CONFIRMABLE,default=cfg.experiment.credit_mode)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(run,args.data,args.archive,args.folder,k,s,args.mode)
                for k in cfg.experiment.models for s in cfg.experiment.seeds]
        rows = [r for j in jobs for r in j.result()]
    with open(args.mode+'_results.csv','w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('model seed book slow pair_gain credit_gain weak_gain strong_gain strong_hits pair credit split'.split())
        w.writerows(rows)
