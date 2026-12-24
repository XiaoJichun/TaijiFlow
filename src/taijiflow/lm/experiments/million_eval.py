"""Evaluate frozen 1M models on Shakespeare and unseen normalized texts."""
from taijiflow.config import cfg
import argparse
import csv
import hashlib
from pathlib import Path
import unicodedata
import zipfile
import torch
from taijiflow.lm.continual.continual_lm import ZIP_HASH
from taijiflow.lm.models.layers import LENGTH
from taijiflow.lm.training.larger_train import STEPS
from taijiflow.lm.experiments.larger_eval import latency,windows
from taijiflow.lm.experiments.long_eval import evidence,blend,bpc
from taijiflow.lm.models.million import MODELS,make
from taijiflow.lm.models.backbones import fuse_decay
from taijiflow.lm.data import corpus

BOOKS = ('bryant-stories','chesterton-thursday','milton-paradise',
         'burgess-busterbrown','edgeworth-parents','whitman-leaves')


def texts(chars,test,archive):
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=ZIP_HASH:
        raise ValueError('unexpected Gutenberg archive')
    ids = {c:i for i,c in enumerate(chars)}
    yield 'shakespeare',test
    with zipfile.ZipFile(archive) as z:
        for title in BOOKS:
            text = z.read('gutenberg/'+title+'.txt').decode('latin1')
            clean = unicodedata.normalize('NFKD',text).replace('\r\n','\n').replace('\r','\n')
            part = clean[-60*LENGTH-1:]
            assert len(part)==60*LENGTH+1
            yield title,torch.tensor([ids.get(c,ids[' ']) for c in part])


def predict(net,x):
    return torch.cat([net(a).softmax(-1) for a in x.split(3)])


@torch.inference_mode()
def evaluate(path,archive,folder,seed,kind):
    torch.set_num_threads(cfg.experiment.threads)
    chars,_,val,test = corpus(path)
    saved = torch.load(folder/f'{kind}-{seed}.pt',weights_only=True)
    assert saved['chars']==chars and saved['steps']==STEPS
    model = make(kind,len(chars)).eval()
    model.load_state_dict(saved['weights'])
    net = fuse_decay(model)
    a,b = windows(val,LENGTH)
    torch.testing.assert_close(net(a[:1]),model(a[:1]))
    p = predict(net,a)
    events = evidence(a)
    s = min((2,4,8,16,32,64),key=lambda alpha:bpc(blend(p,events,alpha),b))
    rows = []
    for book,data in texts(chars,test,archive):
        x,y = windows(data,LENGTH)
        p = predict(net,x)
        results = [bpc(p,y)]
        for n in (LENGTH,3*LENGTH):
            q = blend(p.reshape(-1,n,len(chars)),evidence(x.reshape(-1,n)),s)
            results.append(bpc(q.view_as(p),y))
        rows.append([kind,seed,book,y.numel(),s,*[round(v,7) for v in results]])
    with (folder/f'{kind}-{seed}-scores.csv').open('w',newline='') as f:
        csv.writer(f).writerows(rows)
    print(kind,seed,rows[0],flush=True)


@torch.inference_mode()
def combine(path,folder):
    torch.set_num_threads(cfg.experiment.threads)
    chars,_,_,test = corpus(path)
    x,_ = windows(test,LENGTH)
    rows,times = [],[]
    for seed in range(3):
        for kind in MODELS[seed:]+MODELS[:seed]:
            with (folder/f'{kind}-{seed}-scores.csv').open() as f:
                scores = list(csv.reader(f))
            assert [r[2] for r in scores]==['shakespeare',*BOOKS]
            rows.extend(scores)
            saved = torch.load(folder/f'{kind}-{seed}.pt',weights_only=True)
            net = make(kind,len(chars)).eval()
            net.load_state_dict(saved['weights'])
            params = sum(p.numel() for p in net.parameters())
            ms = latency(fuse_decay(net),x,int(scores[0][4]))
            times.append([kind,seed,params,round(saved['seconds'],3),*ms])
            print(times[-1],flush=True)
    for name,cols,values in [
            ('million_results','model seed book characters strength raw fixed1024 fixed3072',rows),
            ('million_times','model seed parameters train_s raw_ms fixed1024_ms',times)]:
        with open(name+'.csv','w',newline='') as f:
            writer = csv.writer(f,lineterminator='\n')
            writer.writerow(cols.split())
            writer.writerows(values)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for arg in ('data','archive','folder'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--combine',action='store_true')
    args = parser.parse_args()
    if args.combine:
        combine(args.data,args.folder)
    else:
        for s in range(3):
            for k in MODELS:
                evaluate(args.data,args.archive,args.folder,s,k)
