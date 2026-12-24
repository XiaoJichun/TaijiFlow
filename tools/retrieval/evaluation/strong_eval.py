"""Full-budget paired comparison on disjoint-vocabulary recall."""
from taijiflow.config import cfg
import csv
from statistics import median
from time import perf_counter
from taijiflow.retrieval.models.routing import torch,build,sample,alias_map,F,K,V
from taijiflow.retrieval.models.address_flow import AddressFlow


def fit(seed):
    torch.manual_seed(seed)
    net = build('transformer')
    opt = torch.optim.AdamW(net.parameters(),lr=.003)
    generator = torch.Generator().manual_seed(100+seed)
    aliases = alias_map(seed)
    memory = AddressFlow(mode='bounded_vote')
    vote = AddressFlow(mode='vote')
    for i in range(1500):
        k,v,y,_ = sample(generator,aliases,128,8,'all')
        for model in (memory,vote):
            model.update(k,v,y)
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(net(k,v),y).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
    return net.eval(),memory,vote,aliases


@torch.inference_mode()
def evaluate(seed,net,memory,vote,aliases):
    from taijiflow.retrieval.models.address_flow import CompiledAddress
    fast = CompiledAddress(memory)
    methods = {'transformer':lambda k,v:net(k,v,last_only=True).argmax(-1),
               'vote':vote.read,'bounded_vote':memory.read,'compiled':fast.read}
    for n in (8,16,32):
        gen = torch.Generator().manual_seed(91000+seed*100+n)
        data = [sample(gen,aliases,128,n,'all')[:3] for _ in range(32)]
        target = torch.cat([t for k,v,t in data])
        answers = {name:torch.cat([fn(k,v) for k,v,_ in data]) for name,fn in methods.items()}
        assert torch.equal(answers['compiled'],answers['bounded_vote'])
        times = {name:[] for name in methods}
        for rep in range(9):
            names = list(methods)
            for name in names[rep%4:]+names[:rep%4]:
                fn = methods[name]
                start = perf_counter()
                for k,v,_ in data:
                    fn(k,v)
                times[name].append(1000*(perf_counter()-start)/len(data))
        for name in methods:
            yield seed,n,name,int((answers[name]==target).sum()),round(median(times[name]),6)


if __name__=='__main__':
    torch.set_num_threads(cfg.experiment.threads)
    with open('strong_summary.csv','w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['seed','records','model','hits_4096','ms_batch128'])
        for seed in range(3):
            result = fit(seed)
            for row in evaluate(seed,*result):
                out.writerow(row)
                print(*row,flush=True)
            f.flush()
