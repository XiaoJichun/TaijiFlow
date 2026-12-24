"""Train causal sequence classifiers on paired associative recall streams."""
from taijiflow.config import cfg
import argparse
import csv
import time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

K, V, D = 32, 16, 64
MODELS = ('transformer', 'gate', 'taiji', 'slot_gate', 'slot_taiji')


def batch(gen, b, n, split='all'):
    # Unique keys, repeated values allowed. Sample query independently of values.
    keys = torch.rand(b, K, generator=gen).argsort(1)[:, :n]
    pos = torch.randint(n, (b, 1), generator=gen)
    if split == 'all':
        vals = torch.randint(V, (b,n), generator=gen)
    else:
        # Hold out one quarter of the key-value product, balanced per key and value.
        offset = torch.randint(1, 4, (b,n), generator=gen)
        if split == 'unseen':
            offset.scatter_(1, pos, 0)
        vals = 4*torch.randint(V//4, (b,n), generator=gen) + (keys+offset)%4
    target = vals.gather(1,pos).squeeze(1)
    return (torch.cat((keys,keys.gather(1,pos)),1),
            F.pad(vals,(0,1),value=V), target, pos.flatten())


class Recall(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.slots = kind.startswith('slot_')
        self.key, self.val = nn.Embedding(K,D), nn.Embedding(V+1,D)
        self.local = nn.Conv1d(D,D,2,groups=D)
        self.norm = nn.LayerNorm(D)
        self.out = nn.Linear(D,D)
        if kind == 'transformer':
            self.qkv = nn.Linear(D,3*D)
            width = cfg.retrieval.gate_width
        else:
            self.write = nn.Linear(D,D)
            nn.init.constant_(self.write.bias,cfg.retrieval.write_bias)
            if kind.endswith('taiji'):
                # Two role-specific diagonal linear maps indexed by observed IDs.
                self.a, self.b = nn.Embedding(K,D), nn.Embedding(V+1,D)
                nn.init.normal_(self.a.weight,std=.1)
                nn.init.normal_(self.b.weight,std=.1)
            width = 168 if kind.endswith('taiji') else 192
        self.ff = nn.Sequential(nn.LayerNorm(D),nn.Linear(D,width),
                                nn.GELU(),nn.Linear(width,D))
        self.head = nn.Sequential(nn.LayerNorm(D),nn.Linear(D,V))

    def project(self, x, k, v):
        u = self.norm(x)
        if self.kind == 'transformer':
            return self.qkv(u).chunk(3,-1)
        gate = self.write(u).sigmoid()
        if self.kind.endswith('taiji'):
            u = u*(1+self.a(k)+self.b(v))
        return gate,u

    def finish(self, x, mixed):
        h = x+self.out(mixed)
        return self.head(h+self.ff(h))

    def _slot_query(self,k,v):
        """Resolve the final query before projection. Keys must be unique."""
        match = k[:,:-1]==k[:,-1:]
        pos = match.int().argmax(1,keepdim=True)
        # Each local convolution needs only its left neighbour.
        idx = torch.cat(((pos-1).clamp_min(0),pos,
                         torch.full_like(pos,k.size(1)-2),
                         torch.full_like(pos,k.size(1)-1)),1)
        keys,vals = k.gather(1,idx),v.gather(1,idx)
        raw = self.key(keys)+self.val(vals)
        left = torch.stack((raw[:,0]*(pos!=0),raw[:,2]),1)
        center = raw[:,1::2]
        w = self.local.weight[:,0]
        x = center+(left*w[:,0]+center*w[:,1]+self.local.bias)
        g,u = self.project(x[:,0],keys[:,1],vals[:,1])
        cell = (g*u).unflatten(-1,(4,16)).mean(-2)
        return self.finish(x[:,1],(cell*match.any(1,keepdim=True)).repeat(1,4))

    def forward(self,k,v,last_only=False):
        if self.slots and last_only and k.size(1)>1:
            return self._slot_query(k,v)
        x = self.key(k)+self.val(v)
        x = x+self.local(F.pad(x.transpose(1,2),(1,0))).transpose(1,2)
        if self.kind == 'transformer':
            if last_only:
                # At the last position the entire prefix is visible.
                u = self.norm(x)
                w,b = self.qkv.weight,self.qkv.bias
                q = F.linear(u[:,-1:],w[:D],b[:D])
                key,val = F.linear(u,w[D:],b[D:]).chunk(2,-1)
            else:
                q,key,val = self.project(x,k,v)
            mixed = F.scaled_dot_product_attention(
                q[:,None],key[:,None],val[:,None],is_causal=not last_only)[:,0,-1]
        elif self.slots:
            # Each key appears once. Scatter gated writes into 32 x 16 cells.
            g,u = self.project(x[:,:-1],k[:,:-1],v[:,:-1])
            cells = (g*u).unflatten(-1,(4,16)).mean(-2)
            bank = x.new_zeros((len(k),K,16))
            bank.scatter_(1,k[:,:-1,None].expand_as(cells),cells)
            mixed = bank[torch.arange(len(k)),k[:,-1]].repeat(1,4)
        else:
            # Exact final state of s_t = (1-g_t)s_prev + g_t u_t, s_0=0.
            g,u = self.project(x,k,v)
            suffix = (1-g[:,1:]).flip(1).cumprod(1).flip(1)
            mixed = (g*u*F.pad(suffix,(0,0,0,1),value=1)).sum(1)
        return self.finish(x[:,-1],mixed)

    def step(self,k,v,cache=None,read=True):
        raw = self.key(k)+self.val(v)
        prev, state = (torch.zeros_like(raw),None) if cache is None else cache
        w = self.local.weight[:,0]
        x = raw + prev*w[:,0]+raw*w[:,1]+self.local.bias
        if self.kind == 'transformer':
            q,key,val = self.project(x,k,v)
            key,val = key[:,None],val[:,None]
            if state is not None:
                key = torch.cat((state[0],key),1)
                val = torch.cat((state[1],val),1)
            state = key,val
            if read:
                mixed = F.scaled_dot_product_attention(q[:,None,None],key[:,None],
                                                       val[:,None])[:,0,0]
        elif self.slots:
            if state is None:
                state = raw.new_zeros((len(k),K,16))
            idx = torch.arange(len(k))
            if read:
                mixed = state[idx,k].repeat(1,4)
            else:
                g,u = self.project(x,k,v)
                state[idx,k] = (g*u).unflatten(-1,(4,16)).mean(-2)
        else:
            g,u = self.project(x,k,v)
            mixed = state = g*u if state is None else torch.lerp(state,u,g)
        return (self.finish(x,mixed) if read else None), (raw,state)


@torch.no_grad()
def evaluate(net, seed, split, n, examples=cfg.retrieval.eval_examples):
    rng = torch.Generator().manual_seed(seed)
    correct = first = last = nf = nl = 0
    for _ in range(examples//cfg.retrieval.batch_size):
        k,v,y,p = batch(rng,cfg.retrieval.batch_size,n,split)
        hit = net(k,v).argmax(1)==y
        correct += hit.sum().item()
        first += hit[p==0].sum().item()
        last += hit[p==n-1].sum().item()
        nf += (p==0).sum().item()
        nl += (p==n-1).sum().item()
    return correct/examples, first/nf, last/nl


def train(kind,seed,split,steps):
    torch.manual_seed(seed)
    net = Recall(kind)
    opt = torch.optim.AdamW(net.parameters(),lr=cfg.retrieval.lr)
    rng = torch.Generator().manual_seed(seed+cfg.retrieval.train_seed_offset)
    start = time.perf_counter()
    for t in range(steps):
        k,v,y,_ = batch(rng,cfg.retrieval.batch_size,cfg.retrieval.train_records,split)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(k,v),y)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),cfg.retrieval.clip_norm)
        opt.step()
    seconds = time.perf_counter()-start
    print(split,seed,kind,round(seconds,2),round(loss.item(),4),flush=True)
    return net.eval(),seconds


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,default=cfg.retrieval.steps)
    parser.add_argument('--seeds',type=int,default=cfg.retrieval.seed_count)
    parser.add_argument('--output',default=cfg.retrieval.results_file)
    parser.add_argument("--start",type=int,default=cfg.retrieval.seed)
    parser.add_argument('--models',nargs='+',choices=MODELS,default=cfg.retrieval.recall_models)
    args = parser.parse_args()
    torch.set_num_threads(cfg.experiment.threads)
    with Path(args.output).open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('train,seed,model,steps,parameters,seconds,test,records,accuracy,first,last'.split(','))
        for split in ('all','seen'):
            for seed in range(args.start,args.start+args.seeds):
                for kind in args.models:
                    net,duration = train(kind,seed,split,args.steps)
                    for test in (['all'] if split=='all' else ['seen','unseen']):
                        for n in ([4,8,16,32] if split=='all' else [8]):
                            metrics = evaluate(net,10000+seed*100+n,test,n)
                            w.writerow([split,seed,kind,args.steps,sum(p.numel() for p in net.parameters()),
                                        round(duration,4),test,n,*metrics])
                    f.flush()
