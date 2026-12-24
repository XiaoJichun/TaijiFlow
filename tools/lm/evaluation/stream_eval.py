"""Same test targets at every reset interval. No online counts or fine tuning."""
from taijiflow.config import cfg
import argparse
import csv
import math
from pathlib import Path
from statistics import median
from time import perf_counter
import torch
import torch.nn.functional as F
from taijiflow.lm.models.checkpoints import load_model
from taijiflow.lm.data import corpus
from taijiflow.lm.memory.streaming import Stream

LENGTHS = cfg.experiment.stream_lengths
CHUNK = cfg.experiment.stream_chunk


def score(stream,data,length,forget=False):
    n = (len(data)-1)//4096*4096
    total = 0
    for x,y in zip(data[:n].view(-1,length).split(8),data[1:n+1].view(-1,length).split(8)):
        stream.reset()
        for a,b in zip(x.split(CHUNK,1),y.split(CHUNK,1)):
            if forget:
                stream.states[1].pop('matrix',None)
            logits = stream(a)
            total += F.cross_entropy(logits.flatten(0,1),b.flatten(),reduction='sum').item()
    return total/n/math.log(2)


def profile(stream,data,length):
    chunks = data[:length].view(1,-1).split(CHUNK,1)
    times = []
    for _ in range(6):
        stream.reset()
        start = perf_counter()
        for x in chunks:
            stream(x)
        times.append((perf_counter()-start)*1e6/length)
    return stream.state_bytes(),median(times[1:])


@torch.inference_mode()
def run(path,folder):
    chars,_,_,test = corpus(path)
    torch.set_num_threads(cfg.experiment.threads)
    with open('stream_results.csv','w',newline='') as f:
        wr = csv.writer(f,lineterminator='\n')
        wr.writerow('kind,length,bpc0,bpc1,bpc2,mean,reset_matrix_bpc,state_bytes,us_per_char'.split(','))
        for kind in ('wide_localpair','wide','transformer','mamba'):
            streams = []
            for seed in range(3):
                model,alphabet = load_model(folder/f'{kind}-{seed}.pt')
                assert alphabet==chars
                streams.append(Stream(model))
            for length in LENGTHS:
                scores = [score(s,test,length) for s in streams]
                ablated = ''
                if kind=='wide_localpair':
                    ablated = round(sum(score(s,test,length,True) for s in streams)/3,6)
                size,us = profile(streams[0],test,length)
                row = [kind,length,*[round(x,6) for x in scores+[sum(scores)/3]],ablated,size,round(us,4)]
                wr.writerow(row)
                print(row,flush=True)
                f.flush()


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('--folder',type=Path,default=Path(cfg.experiment.folders.training))
    args = p.parse_args()
    run(args.data,args.folder)
