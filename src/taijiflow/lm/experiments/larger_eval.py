"""Matched next-character evaluation. Reset both model and memory at boundaries."""
from taijiflow.config import cfg
import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter
import torch
from taijiflow.lm.models.layers import make, KINDS, LENGTH
from taijiflow.lm.training.larger_train import STEPS
from taijiflow.lm.experiments.long_eval import blend,evidence,bpc
from taijiflow.lm.models.backbones import fuse_decay
from taijiflow.lm.data import corpus


def windows(data,n):
    size = (len(data)-1)//LENGTH*LENGTH
    return data[:size].view(-1,n),data[1:size+1].view(-1,n)


def losses(probs,y):
    bits = -probs.gather(-1,y[...,None]).log2()
    return bits.reshape(-1,LENGTH).mean(1)


def latency(net,x,strength):
    times = {False:[], True:[]}
    for i in range(7):
        for use in (bool(i%2),not i%2):
            start = perf_counter()
            for part in x[:8192//x.size(1)].split(LENGTH//x.size(1)):
                p = net(part).softmax(-1)
                if use:
                    blend(p,evidence(part),strength)
            if i:
                times[use].append((perf_counter()-start)*1000/8)
    return [round(median(times[k]),4) for k in (False,True)]


@torch.inference_mode()
def evaluate(folder,path):
    chars,_,val,test = corpus(path)
    summary,blocks = [],[]
    for seed in range(3):
        for kind in KINDS[seed:]+KINDS[:seed]:
            saved = torch.load(folder/f'{kind}-{seed}.pt',weights_only=True)
            assert saved['chars']==chars and saved['steps']==STEPS
            model = make(kind,len(chars)).eval()
            model.load_state_dict(saved['weights'])
            count = sum(p.numel() for p in model.parameters())
            net = fuse_decay(model)
            z = test[:LENGTH][None]
            torch.testing.assert_close(model(z),net(z))
            torch.testing.assert_close(net(z)[:,:512],net(z[:,:512]),atol=3e-5,rtol=1e-5)
            for n in (512,1024):
                def predict(x):
                    return torch.cat([net(a).softmax(-1) for a in x.split(4)])
                a,b = windows(val,n)
                p,e = predict(a),evidence(a)
                s = min((2,4,8,16,32,64),key=lambda s:bpc(blend(p,e,s),b))
                x,y = windows(test,n)
                raw = predict(x)
                enhanced = blend(raw,evidence(x),s)
                scores = [losses(q,y) for q in (raw,enhanced)]
                assert all(torch.isfinite(t).all() for t in scores)
                for i,(u,v) in enumerate(zip(*scores)):
                    blocks.append([kind,seed,n,i,round(u.item(),7),round(v.item(),7)])
                row = [kind,seed,n,count,round(saved['seconds'],3),s,
                       *[round(t.mean().item(),7) for t in scores],*latency(net,x,s)]
                summary.append(row)
                print(*row,flush=True)
    for name,columns,rows in [
        ('larger_results','model seed window params train_s strength raw_bpc memory_bpc raw_ms memory_ms',summary),
        ('larger_blocks','model seed window block raw_bpc memory_bpc',blocks)]:
        with open(name+'.csv','w',newline='') as f:
            writer = csv.writer(f,lineterminator='\n')
            writer.writerow(columns.split())
            writer.writerows(rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('folder',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(cfg.experiment.threads)
    evaluate(args.folder,args.data)
