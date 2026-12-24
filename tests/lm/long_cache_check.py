"""Compare readout only on the same frozen wide predictions."""
import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter
import torch
from taijiflow.lm.data import corpus
from taijiflow.lm.training.long_train import make
from taijiflow.lm.experiments.long_eval import blocks,bpc,blend,evidence
from taijiflow.lm.memory.context import SharedHistory


def legacy(x,p):
    result = torch.empty_like(p)
    for i,seq in enumerate(x.tolist()):
        cache = SharedHistory()
        for j,c in enumerate(seq):
            result[i,j] = cache.predict(c,p[i,j])
    return result


@torch.inference_mode()
def run(folder,data):
    chars,_,_,test = corpus(data)
    x,y = blocks(test,512)
    for seed in range(3):
        net = make('wide',len(chars))
        net.load_state_dict(torch.load(folder/f'wide-{seed}.pt',weights_only=True)['weights'])
        p = torch.cat([net(a).softmax(-1) for a in x.split(8)])
        for name,fn in [('shared',legacy),('sparse',lambda a,q:blend(q,evidence(a),8))]:
            score = bpc(fn(x,p),y)
            times = []
            for _ in range(5):
                start = perf_counter()
                for j in range(0,16,2):
                    fn(x[j:j+2],p[j:j+2])
                times.append(1000*(perf_counter()-start)/8)
            yield seed,name,round(score,6),round(median(times),4)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('folder',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with open('long_cache.csv','w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['seed','cache','bpc','readout_ms'])
        writer.writerows(run(args.folder,args.data))
