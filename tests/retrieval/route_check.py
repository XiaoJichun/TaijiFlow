"""Independent evaluation of saved models and a discrete deployment variant."""
import argparse
import csv
from statistics import median
from time import perf_counter
from taijiflow.retrieval.models.routing import K, V, KINDS, Path, alias_map, build, sample, torch, nn
from tests.retrieval.check import size
from taijiflow.retrieval.models.revision import last_positions


from taijiflow.retrieval.models.lookup import Lookup


def infer(model,k,v):
    if isinstance(model, Lookup):
        return model(k,v)
    if model.kind in ('transformer','memory','memory_random'):
        return model(k,v,last_only=True).argmax(-1)
    return model(k,v).argmax(-1)


def stream(model,k,v):
    cache = None
    for key,val in zip(k[:,:-1].T,v[:,:-1].T):
        _,cache = model.step(key,val,cache,False)
    result,_ = model.step(k[:,-1],v[:,-1],cache,True)
    if not isinstance(model,Lookup):
        torch.testing.assert_close(result,model(k,v),atol=3e-5,rtol=1e-5)
        if model.kind in ('memory','memory_random'):
            torch.testing.assert_close(result,model(k,v,last_only=True),atol=3e-5,rtol=1e-5)
        result = result.argmax(-1)
    assert torch.equal(result,infer(model,k,v))
    return size(cache)//len(k)


def measure(model,k,v):
    for _ in range(5):
        infer(model,k,v)
    samples = []
    for _ in range(7):
        start = perf_counter()
        for _ in range(20):
            infer(model,k,v)
        samples.append((perf_counter()-start)*50)
    return round(median(samples),4)


@torch.inference_mode()
def verify(folder):
    torch.set_num_threads(1)
    with open('routing_results.csv','w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('seed,model,train,test,n,hits,total,cache_B,batch128_ms,aligned,negative'.split(','))
        for seed in range(3):
            aliases = alias_map(seed)
            for split in ('all','seen'):
                for kind in KINDS:
                    net = build(kind)
                    net.load_state_dict(torch.load(folder/f'{kind}-{split}-{seed}.pt',weights_only=True))
                    models = [(kind,net.eval())]
                    aligned = negative = ''
                    if kind!='transformer':
                        ids, scores = net.match()
                        aligned = (ids==aliases.argsort()).sum().item()
                        negative = (scores<0).sum().item()
                        if ids.unique().numel()==K:
                            models.append((kind+'_lookup',Lookup(net)))
                    tests = [('all',8),('all',32)] if split=='all' else [('unseen',8)]
                    for test,n in tests:
                        gen = torch.Generator().manual_seed(60000+100*seed+n)
                        hits = [0]*len(models)
                        for _ in range(32):
                            k,v,y,pos = sample(gen,aliases,128,n,test)
                            assert (k[:,:-1]<K).all() and (k[:,-1]>=K).all()
                            assert (k[:,-1]==aliases[k[torch.arange(128),pos]]).all()
                            assert (v[:,-1]==V).all()
                            if split=='seen':
                                assert (((k[:,:-1]-v[:,:-1])%4==0).sum(1)==1).all()
                            for i,(_,model) in enumerate(models):
                                hits[i] += (infer(model,k,v)==y).sum().item()
                        for (label,model),count in zip(models,hits):
                            cache = stream(model,k,v)
                            ms = measure(model,k,v) if n==32 else ''
                            writer.writerow([seed,label,split,test,n,count,4096,cache,ms,aligned,negative])
                            if isinstance(model,Lookup):
                                # Verify all pairs, including combinations absent during training.
                                key = torch.arange(K).repeat_interleave(V)
                                val = torch.arange(V).repeat(K)
                                _,state = model.step(key,(val+1)%V,None,False)
                                _,state = model.step(key,val,state,False)
                                answer,_ = model.step(aliases[key],None,state)
                                assert torch.equal(answer.long(),val)
                    f.flush()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path,default=Path('runs'))
    verify(parser.parse_args().folder)
