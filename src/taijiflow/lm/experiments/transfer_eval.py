"""Frozen-model transfer with causal Bayesian weighting of suffix lengths."""
from taijiflow.config import cfg
import argparse
import unicodedata
import zipfile
from statistics import median
from time import perf_counter
import csv
from pathlib import Path
import torch
from taijiflow.lm.continual.continual_lm import BOOKS,datasets
from taijiflow.lm.models.layers import make, KINDS, LENGTH
from taijiflow.lm.experiments.long_eval import blend,evidence,bpc
from taijiflow.lm.models.backbones import fuse_decay


def mix(x,experts):
    """Update the uniform expert prior only on already observed characters."""
    past = torch.stack([p[:,:-1].gather(2,x[:,1:,None]).squeeze(2)
                        for p in experts],dim=2)
    scores = past.double().clamp_min(1e-30).log().cumsum(1)
    weights = torch.nn.functional.pad(scores,(0,0,1,0)).softmax(-1).float()
    return sum(p*weights[:,:,i,None] for i,p in enumerate(experts))


def variants(x,p,strength):
    events = evidence(x)
    fixed = blend(p,events,strength)
    # A match of m characters carries (m-2)^2 votes instead of m-2.
    precise = blend(p,(*events[:2],events[2].square()),strength)
    return fixed,precise,mix(x,(p,fixed,precise))


@torch.inference_mode()
def run(path,archive,folder,confirm=False):
    chars,data = datasets(path,archive)
    titles = BOOKS
    length = 15*LENGTH
    if confirm:
        titles = ('bryant-stories','chesterton-thursday','milton-paradise')
        length = 60*LENGTH
        data = []
        ids = {c:i for i,c in enumerate(chars)}
        with zipfile.ZipFile(archive) as z:
            for title in titles:
                text = z.read('gutenberg/'+title+'.txt').decode('latin1')
                text = unicodedata.normalize('NFKD',text).replace('\r\n','\n').replace('\r','\n')
                part = text[-length-1:]
                assert len(part)==length+1
                data.append((None,None,torch.tensor([ids.get(c,ids[' ']) for c in part])))
    with Path('larger_results.csv').open() as f:
        strengths = {(r['model'],int(r['seed'])):int(r['strength'])
                     for r in csv.DictReader(f) if int(r['window'])==LENGTH}
    for kind in KINDS:
        for seed in range(3):
            saved = torch.load(folder/f'{kind}-{seed}.pt',weights_only=True)
            assert saved['chars']==chars
            net = make(kind,len(chars))
            net.load_state_dict(saved['weights'])
            net = fuse_decay(net.eval())
            for book,(_,_,test) in zip(titles,data):
                seq = test[:length+1]
                x,y = seq[:-1][None],seq[1:][None]
                p = torch.cat([net(part).softmax(-1) for part in
                               x.view(-1,LENGTH).split(4)]).reshape(1,-1,len(chars))
                for window in (LENGTH,3*LENGTH):
                    a = x.view(-1,window)
                    predictions = variants(a,p.view(len(a),window,-1),strengths[kind,seed])
                    times = []
                    if confirm:
                        strength = strengths[kind,seed]
                        q = p.view(len(a),window,-1)
                        samples = [[],[]]
                        for rep in range(4):
                            for i in (rep%2,1-rep%2):
                                start = perf_counter()
                                if i:
                                    variants(a,q,strength)
                                else:
                                    blend(q,evidence(a),strength)
                                if rep:
                                    samples[i].append((perf_counter()-start)*1000/60)
                        times = [round(median(t),5) for t in samples]
                    yield [book,kind,seed,window,round(bpc(p,y),6),
                           *[round(bpc(q.reshape_as(p),y),6) for q in predictions],*times]
            print(kind,seed,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for arg in ('data','archive','folder'):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--confirm",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(cfg.experiment.threads)
    rows = list(run(args.data,args.archive,args.folder,args.confirm))
    with open('transfer_confirm.csv' if args.confirm else 'transfer_results.csv','w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('book model seed history raw fixed squared adaptive'.split()+(['fixed_ms','adaptive_ms'] if args.confirm else []))
        writer.writerows(rows)
