"""Offline conditional readout experiment. No changes to the trained memory."""
from taijiflow.config import cfg
from taijiflow.assets import RETRIEVAL as ASSETS
import csv
import math
from pathlib import Path
from time import perf_counter
from statistics import median
from taijiflow.retrieval.models.routing import torch, nn, F, build, sample, alias_map, K, V

HERE = ASSETS
B = 128


def make_head(width, hidden):
    return nn.Sequential(nn.Linear(width,hidden), nn.SiLU(), nn.Linear(hidden,hidden),
                         nn.SiLU(), nn.Linear(hidden,V))


def train(seed, data):
    torch.manual_seed(seed)
    heads = {'class':make_head(8,71), 'flow':make_head(25,64), 'diffusion':make_head(25,64)}
    opt = torch.optim.AdamW([p for net in heads.values() for p in net.parameters()],lr=.003)
    rng = torch.Generator().manual_seed(90000+seed)
    for _ in range(1500):
        c,y = data(rng)
        # Balanced one-hot coordinates with unit variance per coordinate.
        x = (V*F.one_hot(y,V).float()-1)/math.sqrt(V-1)
        z = torch.randn(x.shape,generator=rng)
        t = torch.rand(B,1,generator=rng)
        a,b = (math.pi*t/2).cos(),(math.pi*t/2).sin()
        loss = F.cross_entropy(heads['class'](c),y)
        loss += F.mse_loss(heads['flow'](torch.cat([c,z.lerp(x,t),t],1)),x-z)
        # Cosine diffusion, v-prediction with time running from clean to noise.
        loss += F.mse_loss(heads['diffusion'](torch.cat([c,a*x+b*z,t],1)),a*z-b*x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return heads


def predict(net,kind,n,c,z):
    if kind in ('base','class'):
        return net(c).argmax(-1)
    x = z
    angle = math.pi/(2*n)
    for i in range(n):
        t = i/n if kind=='flow' else 1-i/n
        u = net(torch.cat([c,x,c.new_full((len(c),1),t)],1))
        if kind=='flow':
            x = x+u/n
        else:
            # Deterministic DDIM rotation from t to t-1/n.
            x = math.cos(angle)*x-math.sin(angle)*u
    return x.argmax(-1)


def timing(net,kind,n,c):
    def run():
        noise = torch.randn(len(c),V) if kind in ('flow','diffusion') else None
        predict(net,kind,n,c,noise)
    for _ in range(4):
        run()
    times = []
    for _ in range(5):
        start = perf_counter()
        for _ in range(20):
            run()
        times.append(1000*(perf_counter()-start)/20)
    return median(times)


def experiment():
    torch.set_num_threads(cfg.experiment.threads)
    net = build('memory')
    net.load_state_dict(torch.load(HERE/'memory-demo.pt',weights_only=True,map_location='cpu'))
    net.eval().requires_grad_(False)
    aliases = alias_map(0)
    w,r = net.codes()

    def records(rng):
        k,v,y,pos = sample(rng,aliases,B,8,'all')
        keys = w[k[:,:-1]]
        state = keys.transpose(1,2) @ net.value(v[:,:-1])
        query = r[k[:,-1]-K,None]
        return state,query,keys[torch.arange(B),pos],y

    def data(rng):
        state,q,_,y = records(rng)
        c = (q @ state).squeeze(1)
        sigma = torch.rand(B,1,generator=rng)*.8
        return c+sigma*torch.randn(c.shape,generator=rng),y

    with (Path('flow_probe.csv')).open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed,head,steps,parameters,clean,noise025,noise060,ms128,overwrite_add,overwrite_delta,overwrite_exact'.split(','))
        for seed in range(3):
            heads = train(seed,data)
            heads['base'] = net.decode
            tests = [(kind,n) for kind in heads for n in
                     ((1,4,8) if kind in ('flow','diffusion') else (1,))]
            hits = {key:[0,0,0] for key in tests}
            writes = [0,0,0]
            rng = torch.Generator().manual_seed(130000+seed)
            with torch.inference_mode():
                for _ in range(32):
                    state,q,key,y = records(rng)
                    c = (q @ state).squeeze(1)
                    eps = torch.randn(c.shape,generator=rng)
                    z = torch.randn(B,V,generator=rng)
                    for kind,n in tests:
                        for j,sigma in enumerate((0,.25,.6)):
                            pred = predict(heads[kind],kind,n,c+sigma*eps,z)
                            hits[kind,n][j] += (pred==y).sum().item()
                    # Same key, a different new value. No old label in the delta rule.
                    new = (y+torch.randint(1,V,(B,),generator=rng))%V
                    old = (key[:,None] @ state).squeeze(1)
                    for j,prev in enumerate((0,old,net.value(y))):
                        updated = state+key[:,:,None]*(net.value(new)-prev)[:,None]
                        pred = net.decode((q @ updated).squeeze(1)).argmax(1)
                        writes[j] += (pred==new).sum().item()
                for kind,n in tests:
                    head = heads[kind]
                    count = sum(p.numel() for p in head.parameters())
                    dur = timing(head,kind,n,c)
                    out.writerow([seed,kind,n,count,*hits[kind,n],round(dur,5),*writes])
            print(seed,hits,writes,flush=True)


if __name__ == '__main__':
    experiment()
