"""Keep the original checkpoint and update model odds on each observed prefix."""
from taijiflow.config import cfg
import argparse
import csv
from pathlib import Path
import torch
from taijiflow.lm.experiments.replay_eval import (KINDS,make,corpus,texts,batch,calibrate,read,
                         evidence,fuse_decay,bpc)
from taijiflow.lm.experiments.transfer_eval import mix


@torch.inference_mode()
def evaluate(path,archive,initial,trained,kind,seed):
    torch.set_num_threads(cfg.experiment.threads)
    chars,_,val,test = corpus(path)
    experts = []
    for checkpoint in (initial/f'{kind}-{seed}.pt',trained/f'{kind}-{seed}-mixed.pt'):
        saved = torch.load(checkpoint,weights_only=True)
        assert saved['chars']==chars
        model = make(kind,len(chars))
        model.load_state_dict(saved['weights'])
        net = fuse_decay(model.eval())
        experts.append((net,calibrate(*batch(net,val))[1]))
    results = []
    for title,data in texts(chars,test,archive):
        outputs = []
        for net,levels in experts:
            p,x,y = batch(net,data)
            outputs.append(read(p,x,levels,evidence(x)))
        combined = mix(x,outputs)
        torch.testing.assert_close(combined.sum(-1),torch.ones_like(x,dtype=torch.float))
        # With equal priors, each full block costs at most one extra bit
        # relative to either single expert, including the last prediction.
        def bits(probs):
            return -probs.gather(-1,y[...,None]).double().log2().sum(1)
        assert (bits(combined)<=torch.minimum(*map(bits,outputs))+1.0001).all()
        results.append([kind,seed,title,*[round(bpc(q,y),7) for q in (*outputs,combined)]])
    return results


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    parser = argparse.ArgumentParser()
    for name in ('data','archive','initial','trained'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--workers',type=int,default=cfg.experiment.single_workers)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(evaluate,args.data,args.archive,args.initial,args.trained,k,s)
                for k in KINDS for s in range(3)]
        rows = [row for job in jobs for row in job.result()]
    with open('replay_guard.csv','w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('model seed book original mixed combined'.split())
        out.writerows(rows)
