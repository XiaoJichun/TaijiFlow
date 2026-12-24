"""Sparse causal suffix updates for fixed blocks. CPU only."""
from taijiflow.config import cfg
import argparse
import csv
import math
from pathlib import Path
from statistics import median
from time import perf_counter
import torch
from taijiflow.lm.training.long_train import make, KINDS, LENGTH
from taijiflow.lm.data import corpus
from taijiflow.lm.models.backbones import fuse_decay


def evidence(blocks):
    # Each past three-character occurrence contributes once, at its
    # longest shared suffix. Group candidates inside each block only.
    rows,values,weights = [],[],[]
    for b,seq in enumerate(blocks.tolist()):
        text = bytes(seq)
        past = {}
        for end in range(3,len(text)+1):
            key = text[end-3:end]
            matches = past.setdefault(key,[])
            for old in matches:
                n = 3
                while n<12 and n<old and text[end-n-1]==text[old-n-1]:
                    n += 1
                rows.append(b*len(text)+end-1)
                values.append(text[old])
                weights.append(n-2)
            matches.append(end)
    return (torch.tensor(rows,dtype=torch.long),torch.tensor(values,dtype=torch.long),
            torch.tensor(weights,dtype=torch.float32))


def blend(probs,events,strength):
    rows,values,weight = events
    flat = probs.flatten(0,1)
    mass = torch.zeros(len(flat)).index_add_(0,rows,weight)
    result = flat*strength
    result.index_put_((rows,values),weight,accumulate=True)
    return (result/(strength+mass[:,None])).view_as(probs)


def blocks(data,n):
    count = (len(data)-1)//LENGTH*LENGTH
    return data[:count].view(-1,n),data[1:count+1].view(-1,n)


def bpc(p,y):
    return -p.gather(-1,y[...,None]).log2().mean().item()


@torch.inference_mode()
def evaluate(folder,data):
    chars,_,val,test = corpus(data)
    for seed in range(3):
        for kind in KINDS:
            saved = torch.load(folder/f'{kind}-{seed}.pt',weights_only=True)
            assert saved['chars']==chars
            net = make(kind,len(chars))
            net.load_state_dict(saved['weights'])
            net = fuse_decay(net.eval())
            for n in (128,256,512):
                def predict(x):
                    return torch.cat([net(part).softmax(-1) for part in x.split(4096//n)])
                a,b = blocks(val,n)
                p,events = predict(a),evidence(a)
                strength = min((2,4,8,16,32,64),key=lambda s:bpc(blend(p,events,s),b))
                x,y = blocks(test,n)
                raw = predict(x)
                enhanced = blend(raw,evidence(x),strength)
                def timed(use):
                    start = perf_counter()
                    for part in x[:8192//n].split(1024//n):
                        probs = net(part).softmax(-1)
                        if use:
                            blend(probs,evidence(part),strength)
                    return (perf_counter()-start)*1000/8
                times = {False:[],True:[]}
                for i in range(6):
                    for use in (bool(i%2),not i%2):
                        times[use].append(timed(use))
                row = [kind,seed,n,round(saved['seconds'],3),strength,
                       round(bpc(raw,y),6),round(bpc(enhanced,y),6),
                       *[round(median(t),4) for t in times.values()]]
                print(*row,flush=True)
                yield row


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('folder',type=Path)
    args = p.parse_args()
    torch.set_num_threads(cfg.experiment.threads)
    with open('long_results.csv','w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('model seed length train_s strength raw_bpc memory_bpc raw_ms memory_ms'.split())
        writer.writerows(evaluate(args.folder,args.data))
