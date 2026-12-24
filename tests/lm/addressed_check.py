"""Check independent streams, then measure eviction on planted exact keys."""
import csv
import torch
from taijiflow.lm.memory.addressed import Successors,lookup,slot


def check():
    gen = torch.Generator().manual_seed(583)
    for capacity in (1,64,512,4096):
        x = torch.randint(65,(4,500),generator=gen)
        x[:,150:220] = x[:,:70]
        x[0,:50] = 5
        y = lookup(x,65,capacity)
        for row,pred in zip(x,y):
            bank = Successors(65,capacity)
            assert [bank.step(c) for c in row.tolist()]==pred.tolist()
            assert bank.entries.numel()*bank.entries.element_size()==4*capacity
        for n in (1,3,4,128,265):
            assert torch.equal(y[:,:n],lookup(x[:,:n],65,capacity))
    from taijiflow.lm.memory.addressed import FeedbackStream,correct
    from taijiflow.lm.memory.dual_state import signals
    base = torch.randn(1,x.size(1),65,generator=gen)
    stream = FeedbackStream(65,512,21.,1.2)
    ref = correct(base+21*signals(x[:1],base)[512],lookup(x[:1],65,512),1.2)
    got = torch.stack([stream.step(z,c) for z,c in zip(base[0],x[0])])
    torch.testing.assert_close(got,ref[0],atol=1e-5,rtol=1e-5)
    print('Streaming, overlap, prefix and storage checks passed.')


def recall():
    # Token 64 occurs only at the two starts of the planted trigram.
    gen = torch.Generator().manual_seed(823)
    for gap in (128,1024,4096,16384):
        counts = {n:[0,0] for n in (64,512,4096)}
        for _ in range(16):
            data = torch.randint(64,(32,gap+7),generator=gen)
            data[:,0] = 64
            data[:,-3:] = data[:,:3]
            for n in counts:
                pred = lookup(data,65,n)[:,-1]
                counts[n][0] += int((pred==data[:,3]).sum())
                counts[n][1] += int(((pred>=0)&(pred!=data[:,3])).sum())
        for n,(hits,wrong) in counts.items():
            assert wrong==0
            yield gap,n,hits,wrong,512-hits-wrong


if __name__=='__main__':
    torch.set_num_threads(1)
    check()
    with open('addressed_recall.csv','w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('gap capacity correct wrong miss'.split())
        w.writerows(recall())
