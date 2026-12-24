"""Verify task, compare streaming and full outputs, profile batched CPU inference."""
import csv
from statistics import median
from time import perf_counter
from taijiflow.retrieval.models.recall import torch, Recall, MODELS, V, batch


def size(state):
    if isinstance(state,tuple):
        return sum(map(size,state))
    return state.numel()*state.element_size()


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    torch.manual_seed(112)
    with open('profile.csv','w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['model','records','cache_bytes_per_sample','batch128_ms'])
        for n in (4,8,16,32):
            for split in ('seen','unseen','all'):
                k,v,y,p = batch(torch.Generator().manual_seed(900+n),128,n,split)
                assert (k[:,:-1].sort().values.diff()!=0).all()
                assert (v[:,-1]==V).all()
                assert (k[torch.arange(len(k)),p]==k[:,-1]).all()
                held = ((k[:,:-1]-v[:,:-1])%4)==0
                if split=='seen':
                    assert not held.any()
                if split=='unseen':
                    assert (held.sum(1)==1).all() and held[torch.arange(len(k)),p].all()
                # Direct dictionary oracle establishes the ceiling.
                table = torch.full((128,32),-1).scatter_(1,k[:,:-1],v[:,:-1])
                assert (table[torch.arange(len(k)),k[:,-1]]==y).all()
            for label in (*MODELS,'transformer_last'):
                last_only = label == 'transformer_last'
                kind = 'transformer' if last_only else label
                net = Recall(kind).eval()
                cache = None
                for t in range(n):
                    _,cache = net.step(k[:,t],v[:,t],cache,read=False)
                nbytes = size(cache)//len(k)
                scores,_ = net.step(k[:,-1],v[:,-1],cache,read=True)
                torch.testing.assert_close(scores,net(k,v),atol=2e-5,rtol=1e-5)
                torch.testing.assert_close(scores,net(k,v,last_only),atol=2e-5,rtol=1e-5)
                for _ in range(5):
                    net(k,v,last_only)
                times = []
                for _ in range(7):
                    start = perf_counter()
                    for _ in range(20):
                        net(k,v,last_only)
                    times.append(1000*(perf_counter()-start)/20)
                writer.writerow([label,n,nbytes,round(median(times),4)])
    print('All task, dictionary and streaming checks passed.')


if __name__ == '__main__':
    check()
