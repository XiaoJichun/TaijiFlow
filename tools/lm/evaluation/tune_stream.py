"""Tune retention on validation only, then evaluate frozen models."""
from taijiflow.config import cfg
import argparse
import csv
from pathlib import Path
import torch
from tools.lm.evaluation.stream_eval import score,profile,LENGTHS
from taijiflow.lm.data import corpus
from taijiflow.lm.memory.streaming import Stream
from taijiflow.lm.models.checkpoints import load_model


@torch.inference_mode()
def run(data,folder):
    torch.set_num_threads(cfg.experiment.threads)
    chars,_,valid,test = corpus(data)
    with open('retention.csv','w',newline='') as f:
        wr = csv.writer(f,lineterminator='\n')
        wr.writerow('kind,setting,length,bpc0,bpc1,bpc2,mean,reset_matrix_bpc,state_bytes,us_per_char'.split(','))
        for kind,key,options in [('wide_localpair','half_life',[4,8,16,32,64,128,None]),
                                 ('transformer','window',[8,16,24,32,48,64,128,None])]:
            models = []
            for i in range(3):
                model,alphabet = load_model(folder/f'{kind}-{i}.pt')
                assert alphabet==chars
                models.append(model)
            def make(model,value):
                return Stream(model,**{key:value})
            scores = {v:score(make(models[0],v),valid,4096) for v in options}
            best = min(scores,key=scores.get)
            print(kind,scores,best,flush=True)
            for length in LENGTHS:
                streams = [make(m,best) for m in models]
                values = [score(s,test,length) for s in streams]
                reset = ''
                if key=='half_life':
                    reset = round(sum(score(s,test,length,True) for s in streams)/3,6)
                size,us = profile(streams[0],test,length)
                row = [kind,best,length,*[round(v,6) for v in values+[sum(values)/3]],reset,size,round(us,4)]
                wr.writerow(row)
                print(row,flush=True)
                f.flush()


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('--folder',type=Path,default=Path(cfg.experiment.folders.training))
    args = p.parse_args()
    run(args.data,args.folder)
