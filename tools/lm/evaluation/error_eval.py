"""Causal prediction-error admission and independent read calibration."""
from taijiflow.config import cfg
from tools.lm.evaluation._paired import run_paired
import torch
from taijiflow.lm.memory.batch import groups, retrieve
from taijiflow.lm.models.checkpoints import load
from taijiflow.lm.experiments.metrics import batch, bits
from taijiflow.lm.training.calibration import calibrate, bonus
from taijiflow.lm.memory.dual_state import signals
from taijiflow.lm.data import corpus
from taijiflow.lm.experiments.million_eval import texts
from taijiflow.lm.memory.addressed import correct


def run(job):
    path,archive,folder,kind,seed = job
    torch.set_num_threads(cfg.experiment.threads)
    chars,_,val,test = corpus(path)
    net = load(folder,kind,chars,seed)
    rows,gains = [],{}
    for name,data in [('validation',val),*texts(chars,test,archive)]:
        x,y,z = batch(net,data,cfg.memory.feedback_reset)
        states = signals(x,z)
        if name=='validation':
            slow = calibrate(z,y,states,(cfg.memory.slow_half_life,))[0].item()
        base = z+slow*states[cfg.memory.slow_half_life]
        for mode in cfg.experiment.error_tables:
            ids,strong = retrieve(x,mode,cfg.memory.memory_reset,logits=z)
            parts = [ids.masked_fill(strong,-1),ids.masked_fill(~strong,-1),*groups(ids,strong,z)]
            if name=='validation':
                gains[mode] = [bonus(base,v,y) for v in parts]
                continue
            g = gains[mode]
            split = correct(correct(base,parts[0],g[0]),parts[1],g[1])
            gated = base
            for v,b in zip(parts[2:],g[2:]):
                gated = correct(gated,v,b)
            rows.append([kind,seed,name,mode,int((ids>=0).sum()),int((ids==y).sum()),
                         slow,*g,bits(split,y),bits(gated,y)])
    return rows


if __name__ == '__main__':
    run_paired(run, 'error_results.csv',
               'model seed book mode hits correct slow weak strong weak_high weak_low strong_high strong_low split gated')
