"""Compare smooth and threshold calibration on identical Bounded28 lookups."""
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
from taijiflow.lm.memory.smooth import features,fit,apply_gain


def run(job):
    path,archive,folder,kind,seed = job
    torch.set_num_threads(cfg.experiment.threads)
    chars,_,val,test = corpus(path)
    net = load(folder,kind,chars,seed)
    rows = []
    for name,data in [('validation',val),*texts(chars,test,archive)]:
        x,y,z = batch(net,data,cfg.memory.feedback_reset)
        states = signals(x,z)
        if name=='validation':
            slow = calibrate(z,y,states,(cfg.memory.slow_half_life,))[0].item()
        base = z+slow*states[cfg.memory.slow_half_life]
        ids,strong = retrieve(x,cfg.memory.smooth_table,cfg.memory.memory_reset,logits=z)
        design = features(z,ids,strong)
        if name=='validation':
            params = fit(base,y,ids,design)
            gates = [bonus(base,v,y) for v in groups(ids,strong,z)]
            continue
        gated = base
        for v,b in zip(groups(ids,strong,z),gates):
            gated = correct(gated,v,b)
        rows.append([kind,seed,name,slow,*params,bits(gated,y),bits(apply_gain(base,ids,design,params),y)])
    return rows


if __name__ == '__main__':
    run_paired(run, 'smooth_results.csv',
               'model seed book slow weak_offset weak_slope strong_offset strong_slope gated smooth')
