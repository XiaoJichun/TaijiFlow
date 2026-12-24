"""Frozen checkpoint evaluation with a bounded, causal character cache."""
from taijiflow.config import cfg
import argparse
import csv
from taijiflow.lm.memory.recent import Recent
from pathlib import Path
from statistics import mean,stdev
import torch
from taijiflow.lm.models.backbones import T, KINDS
from taijiflow.lm.models.checkpoints import load_model
from taijiflow.lm.data import corpus

LENGTHS = cfg.experiment.cache_lengths
WEIGHTS = cfg.experiment.cache_weights


def cache_features(data):
    length = (len(data)-1)//T*T
    seq = data[:length+1].tolist()
    result = {}
    for n in LENGTHS:
        cache = Recent(n)
        stats = []
        for x,y in zip(seq,seq[1:]):
            c = cache.read(x)
            stats.append((c.get(y,0),sum(c.values())))
            cache.observe(y)
        hits,total = torch.tensor(stats,dtype=torch.float64).T
        result[n] = hits,total
    return result


@torch.no_grad()
def probabilities(model,data):
    size = (len(data)-1)//T*T
    x = data[:size].reshape(-1,T)
    pred = torch.cat([model(chunk) for chunk in x.split(32)]).flatten(0,1)
    return pred.double().softmax(-1).gather(1,data[1:size+1,None]).flatten()


def bpc(p,features,n,w):
    hits,total = features[n]
    # Interpolate by w * count / (count+1). Zero when the prefix is missing.
    return -(p+w*(hits-total*p)/(total+1)).log2().mean().item()


def evaluate(path,folder):
    torch.set_num_threads(cfg.experiment.threads)
    chars,_,valid,test = corpus(path)
    vf,tf = cache_features(valid),cache_features(test)
    with open('results.csv','w') as f,open('summary.csv','w') as g:
        wr,sm = csv.writer(f,lineterminator='\n'),csv.writer(g,lineterminator='\n')
        wr.writerow('model,seed,steps,tokens,parameters,train_s,val_bpc,test_bpc,ppl,order,weight,online_bpc'.split(','))
        sm.writerow('model,params,train_s,val_bpc,test_bpc,sd,ppl,online_bpc,online_sd'.split(','))
        for kind in KINDS:
            metrics = []
            for seed in range(3):
                stem = folder/f'{kind}-{seed}'
                model,alphabet = load_model(stem.with_suffix('.pt'))
                assert chars==alphabet
                row = stem.with_suffix('.csv').read_text().strip().split(',')
                val_p = probabilities(model,valid)
                _,n,w = min((bpc(val_p,vf,n,w),n,w) for n in LENGTHS for w in WEIGHTS)
                test_p = probabilities(model,test)
                base = bpc(test_p,tf,n,0)
                assert abs(base-float(row[7]))<1e-5
                online = bpc(test_p,tf,n,w)
                wr.writerow([*row,n,w,round(online,6)])
                metrics.append([float(row[5]),float(row[6]),base,online])
            seconds,v,b,o = zip(*metrics)
            values = (mean(seconds),mean(v),mean(b),stdev(b),2**mean(b),mean(o),stdev(o))
            summary = [kind,row[4],*(round(z,5) for z in values)]
            print(summary,flush=True)
            sm.writerow(summary)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('--folder',type=Path,default=Path(cfg.experiment.folders.training))
    args = parser.parse_args()
    evaluate(args.data,args.folder)
