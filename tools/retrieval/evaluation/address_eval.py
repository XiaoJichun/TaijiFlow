from taijiflow.config import cfg
import csv
import torch
from taijiflow.retrieval.models.routing import alias_map,sample,build,F,V
from taijiflow.retrieval.models.address_flow import AddressFlow


def trial(seed,noise):
    aliases = alias_map(seed)
    rng = torch.Generator().manual_seed(100+seed)
    corrupt = torch.Generator().manual_seed(9900+seed)
    torch.manual_seed(seed)
    net = build('memory')
    opt = torch.optim.AdamW(net.parameters(),lr=.003)
    models = {mode:AddressFlow(mode=mode) for mode in ('vote','flow','bayes')}
    for step in range(1,301):
        k,v,y,_ = sample(rng,aliases,128,8,'seen')
        bad = torch.rand(128,generator=corrupt)<noise
        y = (y+bad*torch.randint(1,V,(128,),generator=corrupt))%V
        for model in models.values():
            model.update(k,v,y)
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(net(k,v),y).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if step not in (1,2,4,8,16,32,100,300):
            continue
        with torch.no_grad():
            test = torch.Generator().manual_seed(77000+seed)
            for n in (8,32):
                a,b,t,_ = sample(test,aliases,4096,n,'unseen')
                preds = {name:m.read(a,b) for name,m in models.items()}
                preds['memory'] = net(a,b,last_only=True).argmax(1)
                for name,p in preds.items():
                    yield seed,noise,step,n,name,int((p==t).sum())


if __name__=='__main__':
    torch.set_num_threads(cfg.experiment.threads)
    with open('address_summary.csv','w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['seed','noise','steps','records','model','hits_4096'])
        for noise in (0,.1):
            for seed in range(3):
                out.writerows(trial(seed,noise))
                f.flush()
