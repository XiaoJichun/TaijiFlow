"""Summaries and paired CPU timing with full cache history."""
from taijiflow.config import cfg
from taijiflow.assets import LM as ASSETS
import argparse
import csv
from pathlib import Path
from statistics import mean,median
from time import perf_counter
import torch
from taijiflow.lm.data import corpus
from taijiflow.lm.models.checkpoints import load_model
from taijiflow.lm.memory.streaming import Stream
from taijiflow.lm.memory.recall_cache import Recall,IndexedRecall,SharedHistory


def summarize():
    with open('recall_results.csv') as f:
        rows = list(csv.DictReader(f))
    keys = ('base','original','fixed_long','learned_short','learned_long')
    with open('recall_summary.csv','w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['model','source',*keys])
        for model in ('wide_localpair','wide','mamba','transformer'):
            for source in ('shakespeare','books'):
                group = [r for r in rows if r['model']==model and
                         (r['book']=='shakespeare')==(source=='shakespeare')]
                assert len(group)==(3 if source=='shakespeare' else 9)
                row = [model,source,*[round(mean(float(r[k]) for r in group),6) for k in keys]]
                print(row,flush=True)
                out.writerow(row)
    for k in keys[:-1]:
        print('wins vs',k,sum(float(r['learned_long'])<float(r[k]) for r in rows),len(rows))


@torch.inference_mode()
def profile(path):
    torch.set_num_threads(cfg.experiment.threads)
    chars,_,_,data = corpus(path)
    model,alphabet = load_model((ASSETS / 'wide_localpair-0.pt'))
    assert chars==alphabet
    stream = Stream(model,half_life=32)
    history = data[:20480].tolist()
    batches = data[20480:24576].split(128)
    jobs = {'base':None,'original':SharedHistory(),'learned_short':Recall(2048),'learned_long':Recall(),'indexed':IndexedRecall()}
    times = {k:[] for k in jobs}
    for repeat in range(11):
        names = list(jobs)
        start = repeat%len(names)
        for name in names[start:]+names[:start]:
            cache = jobs[name]
            if isinstance(cache,Recall):
                cache.prime(history)
            elif cache:
                cache.history[:] = bytes(history[-cache.capacity:])
            stream.reset()
            t0 = perf_counter()
            for batch in batches:
                scores = stream(batch[None])[0].double().softmax(1)
                if cache:
                    scores = torch.stack([cache.predict(x,p) for x,p in zip(batch.tolist(),scores)])
                scores.argmax(1)
            times[name].append((perf_counter()-t0)*1e6/4096)
    with open('recall_cost.csv','w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['mode','us_per_char','history_bytes','index_bytes'])
        for name,cache in jobs.items():
            row = [name,round(median(times[name][1:]),4),len(cache.history) if cache else 0,
                   sum(a.itemsize*len(a) for a in (cache.head,cache.link)) if isinstance(cache,IndexedRecall) else 0]
            out.writerow(row)
            print(row)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('text',type=Path)
    summarize()
    profile(p.parse_args().text)
