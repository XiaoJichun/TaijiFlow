"""Compare original, full mixed update and two shared-backbone readouts."""
from taijiflow.config import cfg
import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter
import torch
from taijiflow.lm.continual.shared_head import MODES,head,features,backbone
from taijiflow.lm.experiments.replay_eval import windows,corpus,texts,LENGTH,HISTORY,calibrate,evidence,read,bpc
from taijiflow.lm.experiments.transfer_eval import mix


def load(initial,trained,out,seed,chars):
    original = backbone(initial,seed,chars)
    full = backbone(trained,seed,chars,'-mixed')
    heads = []
    for mode in MODES:
        m = head(mode,len(chars))
        m.load_state_dict(torch.load(out/f'{mode}-{seed}.pt',weights_only=True))
        heads.append(m.eval())
    return original,full,*heads


def predictions(models,x):
    original,full,last,layers = models
    outputs = []
    for a in x.reshape(-1,LENGTH).split(3):
        raw,u,v = features(original,a)
        outputs.append([p.softmax(-1) for p in (raw,full(a),raw+last(u),raw+layers(v))])
    return [torch.cat(q).reshape(*x.shape,-1) for q in zip(*outputs)]


def levels(models,val):
    a,b = windows(val,HISTORY)
    return [calibrate(p,a,b)[1] for p in predictions(models,a)]


@torch.inference_mode()
def score(path,archive,initial,trained,out,seed):
    torch.set_num_threads(cfg.experiment.threads)
    chars,_,val,test = corpus(path)
    models = load(initial,trained,out,seed,chars)
    params = levels(models,val)
    baseline = {}
    with Path('replay_guard.csv').open() as f:
        for row in csv.DictReader(f):
            if row['model']=='wide' and int(row['seed'])==seed:
                baseline[row['book']] = float(row['combined'])
    rows = []
    for book,data in texts(chars,test,archive):
        x,y = windows(data,HISTORY)
        events = evidence(x)
        probs = [read(p,x,s,events) for p,s in zip(predictions(models,x),params)]
        for name,p in zip(('full',*MODES),probs[1:]):
            combined = mix(x,[probs[0],p])
            loss = bpc(combined,y)
            assert loss<=min(bpc(probs[0],y),bpc(p,y))+1/HISTORY+1e-6
            if name=='full':
                assert abs(loss-baseline[book])<1e-5
            rows.append([seed,book,name,*[round(bpc(q,y),7) for q in (probs[0],p,combined)]])
    print(seed,'scores checked',flush=True)
    return rows


def deploy(models,x,params,index):
    base = models[0]
    a = x.view(-1,LENGTH)
    if index==1:
        logits,other = base(a),models[1](a)
    elif index==2:
        h = base[:-1](a)
        logits = base[-1](h)
        other = logits+models[2](h)
    else:
        logits,_,v = features(base,a)
        other = logits+models[3](v)
    events = evidence(x)
    return mix(x,[read(q.softmax(-1).reshape(*x.shape,-1),x,params[i],events)
                  for q,i in [(logits,0),(other,index)]])


@torch.inference_mode()
def timing(path,initial,trained,out):
    torch.set_num_threads(cfg.experiment.threads)
    chars,_,val,test = corpus(path)
    x,_ = windows(test,HISTORY)
    for seed in range(3):
        models = load(initial,trained,out,seed,chars)
        params = levels(models,val)
        times = {i:[] for i in (1,2,3)}
        sample = x[:1]
        events = evidence(sample)
        ref = [read(p,sample,s,events) for p,s in zip(predictions(models,sample),params)]
        for i in times:
            torch.testing.assert_close(deploy(models,sample,params,i),mix(sample,[ref[0],ref[i]]))
        for rep in range(6):
            for j in range(3):
                i = 1+(j+rep)%3
                start = perf_counter()
                deploy(models,x[rep:rep+1],params,i)
                times[i].append(1000*(perf_counter()-start))
        for i,name in enumerate(('full',*MODES),1):
            yield seed,name,sum(p.numel() for p in models[i].parameters()),round(median(times[i]),4)


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    parser = argparse.ArgumentParser()
    for name in ('data','archive','initial','trained','out'):
        parser.add_argument(name,type=Path)
    a = parser.parse_args()
    with ProcessPoolExecutor(3) as pool:
        jobs = [pool.submit(score,a.data,a.archive,a.initial,a.trained,a.out,s) for s in range(3)]
        rows = [row for job in jobs for row in job.result()]
    for name,header,data in [('shared_results','seed book mode base updated combined',rows),
                             ('shared_times','seed mode extra_parameters ms_3072',list(timing(a.data,a.initial,a.trained,a.out)))]:
        with open(name+'.csv','w',newline='') as f:
            writer = csv.writer(f,lineterminator='\n')
            writer.writerow(header.split())
            writer.writerows(data)
