"""Prefilled paired test. Only writes to the query bucket can affect its result."""
from taijiflow.config import cfg
import csv
import torch
from taijiflow.lm.memory.compact_address import memory_for
from tools.lm.retrieval.compact_recall import trial,GAPS


spec = cfg.recall

def recall(data,mode,check=False):
    m = memory_for(mode)
    keys = (data[:,:-2]*65+data[:,1:-1])*65+data[:,2:]
    slots = (keys+keys.div(m.width,rounding_mode='floor')*1597)%m.width
    positions = (slots[:,:-1]==slots[:,-1:]).nonzero().tolist()
    banks = [memory_for(mode) for _ in data]
    for b,p in positions:
        banks[b].put(int(keys[b,p]),int(data[b,p+3]))
    result = torch.tensor([bank.get(int(k)) for bank,k in zip(banks,keys[:,-1])])
    if check:
        for x,y in zip(data[:2],result[:2]):
            ref = memory_for(mode)
            for token in x.tolist():
                value = ref.step(token)
            assert value==y.item()
    return result


def run():
    torch.set_num_threads(cfg.experiment.threads)
    for gap in GAPS:
        x,pre = trial(gap)
        # A full key/value repeat 128 symbols apart, with identical or revised value.
        prior = torch.cat([x[:,:4],pre[:,4-spec.spacing:]],1)
        for case in ('single','repeat','changed','busy-single','busy-repeat'):
            prefix = pre.clone()
            if case.startswith('busy'):
                prefix = pre[:,:spec.prefill//spec.busy_repeats].repeat(1,spec.busy_repeats)
            if case in ('repeat','changed','busy-repeat'):
                prefix[:,-spec.spacing:] = prior
                if case=='changed':
                    prefix[:,3-spec.spacing] = (prefix[:,3-spec.spacing]+1)%64
            data = torch.cat((prefix,x),1)
            for mode in ('direct','pair','protected','credit','renew'):
                pred = torch.cat([recall(t,mode,i==0) for i,t in enumerate(data.split(spec.lookup_batch))])
                hits = int((pred==x[:,3]).sum())
                miss = int((pred==-1).sum())
                assert hits+miss==len(pred)
                yield gap,case,mode,hits,len(pred)-hits-miss,miss


if __name__=='__main__':
    with open('credit_recall.csv','w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('gap case mode correct wrong miss'.split())
        writer.writerows(run())
