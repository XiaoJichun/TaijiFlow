"""Compare fixed and gated mixers, fit cache choices strictly on validation."""
from taijiflow.config import cfg
import argparse
import csv
from pathlib import Path
from statistics import mean, stdev
import torch
from taijiflow.lm.models.checkpoints import load_model
from taijiflow.lm.experiments.evaluate import probabilities
from taijiflow.lm.memory.recent import Recent, LIMIT
from taijiflow.lm.memory.context import ORDERS, interpolate
from taijiflow.lm.models.backbones import KINDS, EXPERIMENTS, T
from taijiflow.lm.data import corpus

SETTINGS = {
    'original': [((n,),LIMIT,1,w) for n in (2,4,8) for w in (0,.1,.25,.5)],
    'single': [((n,),LIMIT,1,w) for n in range(2,9) for w in (0,.1,.25,.5,.65,.8,1.)],
    'budget': [(ORDERS,LIMIT//len(ORDERS),a,w) for a in (1,2,4,8,16) for w in (.5,.75,1.)],
    'long': [(ORDERS,LIMIT,a,w) for a in (1,2,4,8,16) for w in (.5,.75,1.)],
}


def features(data):
    seq = data[:(len(data)-1)//T*T+1].tolist()
    out = {}
    for configs in SETTINGS.values():
        for orders,limit,_,_ in configs:
            for n in orders:
                if (n,limit) in out:
                    continue
                recent = Recent(n,limit)
                rows = []
                for token,target in zip(seq,seq[1:]):
                    counts = recent.read(token)
                    rows.append((counts.get(target,0),sum(counts.values())))
                    recent.observe(target)
                out[n,limit] = torch.tensor(rows,dtype=torch.float64).T
    return out


def entropy(p):
    return -p.log2().mean().item()


def score(p,feat,config):
    orders,limit,a,w = config
    for n in orders:
        hits,total = feat[n,limit]
        p = interpolate(p,hits,total,a,w)
    return entropy(p)


def run(path,folder):
    torch.set_num_threads(cfg.experiment.threads)
    chars,_,valid,test = corpus(path)
    vf,tf = features(valid),features(test)
    with open('comparison.csv','w') as f,open('comparison_summary.csv','w') as g:
        log = csv.writer(f,lineterminator='\n')
        summary = csv.writer(g,lineterminator='\n')
        log.writerow('kind,seed,parameters,train_s,cache,orders,limit_per_order,strength,weight,val_bpc,test_bpc'.split(','))
        summary.writerow(['kind','parameters','train_s','base','base_sd',*SETTINGS,'long_sd'])
        for kind in EXPERIMENTS+KINDS:
            metrics = []
            for seed in range(3):
                stem = folder/f'{kind}-{seed}'
                model,alphabet = load_model(stem.with_suffix('.pt'))
                assert chars==alphabet
                raw = stem.with_suffix('.csv').read_text().strip().split(',')
                vp = probabilities(model,valid)
                configs = {name:min(options,key=lambda c:score(vp,vf,c))
                           for name,options in SETTINGS.items()}
                tp = probabilities(model,test)
                assert abs(entropy(tp)-float(raw[7]))<1e-5
                log.writerow([kind,seed,raw[4],raw[5],'base','','','','',entropy(vp),entropy(tp)])
                row = [float(raw[5]),entropy(tp)]
                for name,c in configs.items():
                    val = score(vp,vf,c)
                    held = score(tp,tf,c)
                    log.writerow([kind,seed,raw[4],raw[5],name,'+'.join(map(str,c[0])),*c[1:],val,held])
                    row.append(held)
                metrics.append(row)
                f.flush()
            seconds,base,*scores = zip(*metrics)
            values = [mean(seconds),mean(base),stdev(base),*map(mean,scores),stdev(scores[-1])]
            line = [kind,raw[4],*(round(x,6) for x in values)]
            print(line,flush=True)
            summary.writerow(line)
            g.flush()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('--folder',type=Path,default=Path(cfg.experiment.folders.training))
    args = parser.parse_args()
    run(args.data,args.folder)
