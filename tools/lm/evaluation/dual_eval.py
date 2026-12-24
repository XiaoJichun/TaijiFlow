"""Reset the base every 1024 positions, independently vary feedback horizon."""
from taijiflow.config import cfg
import argparse
import csv
from pathlib import Path
import torch
from taijiflow.lm.experiments.metrics import bits
from taijiflow.lm.models.checkpoints import load
from taijiflow.lm.memory.dual_state import signals, Readout, MODES
from taijiflow.lm.data import corpus
from taijiflow.lm.experiments.million_eval import texts


@torch.inference_mode()
def run(path,archive,folder,out,kind,seed):
    torch.set_num_threads(cfg.experiment.threads)
    chars,_,_,test = corpus(path)
    net = load(folder,kind,chars,seed)
    heads = {m:Readout(len(chars),m).eval() for m in MODES}
    saved = torch.load(out/f'{kind}-{seed}.pt',weights_only=True)
    for m,l in heads.items():
        l.load_state_dict(saved[m])
    rows = []
    for book,data in texts(chars,test,archive):
        n = (len(data)-1)//cfg.memory.feedback_reset*cfg.memory.feedback_reset
        x = data[:n].reshape(-1,cfg.model.large.context)
        hidden = torch.cat([net[:-1](part) for part in x.split(2)])
        raw = net[-1](hidden)
        for length in (cfg.model.large.context,cfg.memory.feedback_reset):
            h = hidden.reshape(-1,length,hidden.size(-1))
            base = raw.reshape(-1,length,len(chars))
            states = signals(x.reshape(-1,length),base)
            y = data[1:n+1].reshape(-1,length)
            scores = [bits(base,y)]+[bits(l(h,base,states),y) for l in heads.values()]
            # Remove the slow channel at inference, keeping learned weights fixed.
            states[cfg.memory.slow_half_life].zero_()
            scores.append(bits(heads['dual'](h,base,states),y))
            rows.append([kind,seed,book,length,n,*[round(v,7) for v in scores]])
    print(kind,seed,'scored',flush=True)
    return rows


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    p = argparse.ArgumentParser()
    for name in ('data','archive','folder','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--workers',type=int,default=cfg.experiment.single_workers)
    a = p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = [pool.submit(run,a.data,a.archive,a.folder,a.out,k,s)
                for k in cfg.experiment.models for s in cfg.experiment.seeds]
        results = [row for job in jobs for row in job.result()]
    with open('dual_results.csv','w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['model','seed','book','history','count','base',*MODES,'no_slow'])
        writer.writerows(results)
