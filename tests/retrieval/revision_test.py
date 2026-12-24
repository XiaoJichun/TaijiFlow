"""Frozen model test, seeded updates, checks on unaffected keys and timing."""
from taijiflow.assets import RETRIEVAL as ASSETS
import csv
from pathlib import Path
from statistics import median
from time import perf_counter
from taijiflow.retrieval.models.routing import torch, build, alias_map, K, V
from taijiflow.retrieval.models.lookup import Lookup
from taijiflow.retrieval.models.revision import EditableMemory

HERE = ASSETS
B = 128


def measure(fn):
    for _ in range(5):
        fn()
    times = []
    for _ in range(5):
        start = perf_counter()
        for _ in range(100):
            fn()
        times.append((perf_counter()-start)*1e4)
    return round(median(times),2)


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    net = build('memory')
    net.load_state_dict(torch.load(HERE/'memory-demo.pt',weights_only=True,map_location='cpu'))
    net.eval()
    w,r = net.codes()
    dense,hard,table = EditableMemory(net),EditableMemory(net,hard=True),Lookup(net)
    aliases = alias_map(0)
    for model in (dense,hard,table):
        try:
            model(torch.tensor([[0,1,aliases[2].item()]]),torch.tensor([[1,2,V]]))
        except ValueError:
            assert model is not dense
        else:
            assert model is dense
    check = hard.empty(1)
    src = torch.tensor([3])
    hard.write(check,src,torch.tensor([4]))
    before = check[0].clone()
    hard.write(check,src,torch.tensor([4]))
    assert torch.equal(before,check[0])
    for seq in (dense,hard,table):
        k = torch.tensor([[3,3,3,aliases[3].item()]])
        v = torch.tensor([[3,5,7,V]])
        ans = seq(k,v)
        assert (ans if seq is table else ans.argmax(-1)).item()==7
    rng = torch.Generator().manual_seed(920000)
    with (Path('revision_results.csv')).open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('keys,pattern,step,method,target_hits,target_n,untouched_hits,untouched_n'.split(','))
        for n in (8,32):
            for pattern in ('single','mixed'):
                counts = {}
                edited = 1 if pattern=='single' else n//2
                for _ in range(32):
                    ids = torch.rand(B,K,generator=rng).argsort(1)[:,:n]
                    q = aliases[ids]
                    labels = torch.randint(V,(B,n),generator=rng)
                    keys = w[ids]
                    init = keys.transpose(1,2) @ net.value(labels)
                    add = delta = init
                    bank = hard.empty(B)
                    lookup = None
                    history_k,history_v = [ids],[labels.clone()]
                    for k,v in zip(ids.T,labels.T):
                        hard.write(bank,k,v)
                        _,lookup = table.step(k,v,lookup,False)
                    idx = torch.arange(B)
                    for t in range(65):
                        if t:
                            col = (t-1)%edited
                            k = ids[:,col]
                            labels[:,col] = (labels[:,col]+torch.randint(1,V,(B,),generator=rng))%V
                            v = labels[:,col]
                            history_k.append(k[:,None])
                            history_v.append(v[:,None].clone())
                            a = w[k,None]
                            target = net.value(v)[:,None]
                            add = add + a.transpose(1,2) @ target
                            delta = delta + a.transpose(1,2) @ (target-a@delta)
                            hard.write(bank,k,v)
                            _,lookup = table.step(k,v,lookup,False)
                        if t not in (0,1,8,64):
                            continue
                        ref = net.decode(r[q-K] @ (keys.transpose(1,2) @ net.value(labels)))
                        logits = dense.read(bank,q)
                        torch.testing.assert_close(logits,ref,atol=4e-5,rtol=1e-5)
                        answers = dict(add=net.decode(r[q-K] @ add).argmax(-1),
                                       delta=net.decode(r[q-K] @ delta).argmax(-1),
                                       dense=logits.argmax(-1),hard=hard.read(bank,q).argmax(-1),
                                       table=table.answers[q-K,lookup[idx[:,None],table.ids[q-K]].long()])
                        for method,ans in answers.items():
                            hits = ans==labels
                            stat = counts.setdefault((t,method),[0,0,0,0])
                            cut = min(t,edited) if t else 1
                            stat[0] += hits[:,:cut].sum().item()
                            stat[1] += B*cut
                            stat[2] += hits[:,cut:].sum().item()
                            stat[3] += B*(n-cut)
                        if t==64:
                            chosen = torch.randint(n,(B,),generator=rng)
                            query = q[idx,chosen]
                            history_k.append(query[:,None])
                            history_v.append(torch.full((B,1),V))
                            x,y = torch.cat(history_k,1),torch.cat(history_v,1)
                            assert torch.equal(table(x,y),table.step(query,None,lookup)[0])
                            torch.testing.assert_close(hard(x,y),hard.read(bank,query))
                for (t,method),stats in counts.items():
                    out.writerow([n,pattern,t,method,*stats])
                f.flush()
    # Compare in-place updates at the same API boundary. No state copies.
    def delta_write():
        key = w[k,None]
        residual = net.value(v)[:,None] - key @ delta
        delta.baddbmm_(key.transpose(1,2),residual)

    with (Path('revision_cost.csv')).open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['method','cache_B','write_us128','query_us128'])
        for name, state, write, read in [
            ('delta',(delta,),delta_write,
             lambda: net.decode((r[query-K,None]@delta).squeeze(1)).argmax(-1)),
            ('dense',bank,lambda: dense.write(bank,k,v),lambda: dense.read(bank,query).argmax(-1)),
            ('hard',bank,lambda: hard.write(bank,k,v),lambda: hard.read(bank,query).argmax(-1)),
            ('table',(lookup,),lambda: table.step(k,v,lookup,False),lambda: table.step(query,None,lookup)[0])]:
            out.writerow([name,sum(a.numel()*a.element_size() for a in state)//B,measure(write),measure(read)])
    print('Reconstruction, missing key and batch-stream checks passed.')


if __name__ == '__main__':
    run()
