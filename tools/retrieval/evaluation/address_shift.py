"""Change half the query aliases after a stationary period."""
from taijiflow.config import cfg
import csv
import torch
from taijiflow.retrieval.models.routing import alias_map,sample,V
from taijiflow.retrieval.models.address_flow import AddressFlow


def trial(seed):
    aliases = alias_map(seed)
    rng = torch.Generator().manual_seed(2000+seed)
    changed = torch.randperm(len(aliases),generator=rng)[:16]
    shifted = aliases.clone()
    shifted[changed] = aliases[changed.roll(1)]
    models = {(name,r):AddressFlow(mode=name)
              for name in ('vote','flow','bounded','bounded_vote') for r in (1.,.5)}
    for step in range(-15,9):
        current = aliases if step<=0 else shifted
        k,v,y,_ = sample(rng,current,128,8,'seen')
        y = (y+(torch.rand(128,generator=rng)<.1)*torch.randint(1,V,(128,),generator=rng))%V
        for (_,r),m in models.items():
            m.update(k,v,y,retention=r)
        if step not in (0,1,2,3,4,8):
            continue
        test = torch.Generator().manual_seed(88000+seed)
        a,b,t,_ = sample(test,shifted,4096,32,'unseen')
        mask = torch.isin(a[:,-1],aliases[changed])
        for (name,r),m in models.items():
            hits = m.read(a,b)==t
            for group,idx in [('changed',mask),('stable',~mask)]:
                yield seed,step,name,r,group,int(hits[idx].sum()),int(idx.sum())


if __name__=='__main__':
    torch.set_num_threads(cfg.experiment.threads)
    with open('address_shift.csv','w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['seed','step','model','retention','group','hits','total'])
        for seed in range(20,40):
            out.writerows(trial(seed))
