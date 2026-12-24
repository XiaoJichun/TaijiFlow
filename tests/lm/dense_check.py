from pathlib import Path
from statistics import median
from time import perf_counter
import argparse
import csv
import torch
from taijiflow.lm.data import corpus
from taijiflow.lm.memory.addressed import FeedbackStream,correct
from taijiflow.lm.memory.dual_state import signals
from taijiflow.lm.memory.compact_address import DENSE,Dense,compact_lookup,memory_for


def check():
    gen = torch.Generator().manual_seed(28)
    for name in DENSE:
        m = Dense(name)
        assert len(m.entries)==16384
        size = m.ways*m.width
        test = torch.randint(m.mask+1,(size,),generator=gen).tolist()
        for j in torch.randperm(size,generator=gen).tolist():
            m._store(j,test[j])
        assert all(m._load(i)==v for i,v in enumerate(test))
        m = Dense(name)
        for k in range(65**3):
            i,tag = m.address(k)
            q = tag//65-1
            assert q*m.width+(i-q*1597)%m.width==k
            m.put(k,k%65)
            assert m.get(k)==k%65
        for k in range(65**3):
            assert m.get(k) in (-1,k%65)
        # Exercise promotion, overwrite, and eviction in every bucket.
        m = Dense(name)
        for i in range(m.width):
            a,b,c = [q*m.width+(i-q*1597)%m.width for q in range(3)]
            m.put(a,0)
            m.put(b,64)
            assert m.get(a)==(0 if m.ways==2 else -1)
            m.put(a,33)
            m.put(a,12)
            assert m.get(b)==(64 if m.ways==2 else -1)
            m.put(c,1)
            assert m.get(a)==(12 if m.ways==2 else -1)
            assert m.get(b)==-1 and m.get(c)==1
        x = torch.randint(65,(1,4096),generator=gen)
        x[:,23:43] = x[:,:20]
        raw = torch.randn(1,4096,65,generator=gen)
        ids = compact_lookup(x,name)
        expected = correct(raw+21*signals(x,raw)[512],ids,1.)
        stream = FeedbackStream(65,size,21.,1.,compact=name)
        got = torch.stack([stream.step(z,c) for z,c in zip(raw[0],x[0])])
        torch.testing.assert_close(got,expected[0],atol=1e-5,rtol=1e-5)
        print(name,size,'passed')


def timing(path):
    _,_,_,test = corpus(path)
    sequences = test[:12*4096].view(-1,4096).tolist()
    modes = ('direct','pair',*DENSE)
    times = {m:[] for m in modes}
    for rep in range(9):
        for j in range(4):
            m = modes[(rep+j)%4]
            start = perf_counter()
            for seq in sequences:
                mem = memory_for(m)
                for x in seq:
                    mem.step(x)
            if rep:
                times[m].append((perf_counter()-start)*1000/48)
    with open('dense_times.csv','w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['mode','ms_per_1024'])
        for m,v in times.items():
            w.writerow([m,round(median(v),5)])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    torch.set_num_threads(1)
    check()
    timing(p.parse_args().path)
