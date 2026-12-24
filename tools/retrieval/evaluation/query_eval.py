"""Paired single-query recall. Timings exclude data generation."""
from taijiflow.config import cfg
import csv
from statistics import median
from time import perf_counter
from taijiflow.retrieval.models.recall import Recall,batch,torch,F


def fit(kind,seed):
    torch.manual_seed(seed)
    model = Recall(kind)
    gen = torch.Generator().manual_seed(seed+100)
    opt = torch.optim.AdamW(model.parameters(),lr=.003)
    for _ in range(300):
        k,v,y,_ = batch(gen,128,8)
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(k,v),y).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    return model.eval()


@torch.inference_mode()
def measure(model,n):
    gen = torch.Generator().manual_seed(900+n)
    samples = [batch(gen,128,n)[:3] for _ in range(32)]
    def run(fast):
        return torch.cat([model(k,v,last_only=fast) for k,v,_ in samples])
    logits = run(True)
    if model.slots:
        ref = run(False)
        torch.testing.assert_close(ref,logits,atol=1e-5,rtol=1e-5)
        assert torch.equal(ref.argmax(1),logits.argmax(1))
    hits = (logits.argmax(1)==torch.cat([s[2] for s in samples])).sum().item()
    for fast in ([False,True] if model.slots else [True]):
        times = []
        for _ in range(7):
            start = perf_counter()
            run(fast)
            times.append(1000*(perf_counter()-start)/len(samples))
        yield [model.kind,fast,n,hits,round(median(times),4)]


if __name__=='__main__':
    torch.set_num_threads(cfg.experiment.threads)
    with open('query_summary.csv','w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['seed','model','last_only','pairs','hits_4096','ms_batch128'])
        for seed in range(3):
            for kind in ('slot_taiji','transformer'):
                net = fit(kind,seed)
                for n in (8,16,32):
                    for row in measure(net,n):
                        writer.writerow([seed,*row])
                        print(seed,*row,flush=True)
                f.flush()
