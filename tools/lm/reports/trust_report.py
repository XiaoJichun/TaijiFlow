"""Paired speed comparison with the original sequential interpolation."""
from taijiflow.config import cfg
from taijiflow.assets import LM as ASSETS
import argparse
import csv
import math
from pathlib import Path
from statistics import mean,median
from time import perf_counter
import torch
from taijiflow.lm.data import corpus
from taijiflow.lm.models.checkpoints import load_model
from taijiflow.lm.memory.streaming import Stream
from taijiflow.lm.memory.recall_cache import Recall,IndexedRecall


def sequential(cache,token,p):
    result = p.tolist()
    for counts,(bias,freq,confidence) in zip(cache.read(token),cache.params):
        if not counts:
            continue
        n = sum(counts.values())
        logit = bias+freq*math.log(n)+confidence*(max(counts.values())/n-1)
        weight = 1/(1+math.exp(-logit))
        result = [x*(1-weight) for x in result]
        for i,count in counts.items():
            result[i] += weight*count/n
    return p.new_tensor(result)


def report():
    with open('trust_results.csv') as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==96 and all(float(r['safe_tail'])==0 for r in rows)
    print('Confidence wins',sum(float(r['new_bpc'])<float(r['old_bpc']) for r in rows))
    with open('trust_summary.csv','w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['model','source','limit',*list(rows[0])[4:]])
        for model in ('wide_localpair','wide','mamba','transformer'):
            for source in ('shakespeare','books'):
                for limit in ('2048','16384'):
                    batch = [r for r in rows if r['model']==model and r['limit']==limit and
                             (r['book']=='shakespeare')==(source=='shakespeare')]
                    row = [model,source,limit,*[round(mean(float(r[k]) for r in batch),6)
                                                for k in list(rows[0])[4:]]]
                    out.writerow(row)
                    if model=='wide_localpair':
                        print(row,flush=True)


@torch.inference_mode()
def profile(path):
    torch.set_num_threads(cfg.experiment.threads)
    chars,_,_,data = corpus(path)
    model,alphabet = load_model((ASSETS / 'wide_localpair-0.pt'))
    assert chars==alphabet
    stream = Stream(model,half_life=32)
    history = data[:20480].tolist()
    batches = data[20480:24576].split(128)
    with open('trust_cost.csv','w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['mode','sequential','combined','guarded'])
        for name,cache in [('short',Recall(2048)),('long',Recall()),('indexed',IndexedRecall())]:
            times = [[],[],[]]
            methods = [lambda x,p:sequential(cache,x,p),cache.predict,
                       lambda x,p:cache.predict(x,p,guard=True)]
            for repeat in range(7):
                for j in range(3):
                    idx = (repeat+j)%3
                    predict = methods[idx]
                    cache.prime(history)
                    stream.reset()
                    start = perf_counter()
                    for batch in batches:
                        probs = stream(batch[None])[0].double().softmax(1)
                        torch.stack([predict(x,p) for x,p in zip(batch.tolist(),probs)]).argmax(1)
                    times[idx].append((perf_counter()-start)*1e6/4096)
            row = [name,*[round(median(t[1:]),4) for t in times]]
            out.writerow(row)
            print(row,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('text',type=Path)
    report()
    profile(p.parse_args().text)
