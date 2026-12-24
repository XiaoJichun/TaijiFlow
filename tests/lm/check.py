"""Check causal isolation and the parallel delta recurrence including gradients."""
import torch
from taijiflow.lm.models.backbones import build, LOCAL, FLOW_LOCAL, KINDS, EXPERIMENTS, delta_scan, T

torch.set_num_threads(1)
torch.manual_seed(909)
for kind in KINDS+EXPERIMENTS+LOCAL+FLOW_LOCAL:
    model = build(kind,65).eval()
    x = torch.randint(65,(4,T))
    with torch.no_grad():
        ref = model(x)
        for end in (1,7,24,47):
            y = x.clone()
            y[:,end:] = (y[:,end:]+1)%65
            torch.testing.assert_close(ref[:,:end],model(y)[:,:end],rtol=1e-4,atol=1e-5)
            torch.testing.assert_close(ref[:,:end],model(x[:,:end]),rtol=1e-4,atol=1e-5)
    print(kind,'causal')

def sequential(q,k,v,beta):
    state = q.new_zeros(q.shape[0],q.shape[1],q.size(-1),v.size(-1))
    outputs = []
    for i in range(q.size(2)):
        key = k[:,:,i:i+1]
        error = beta[:,:,i:i+1]*(v[:,:,i:i+1]-key@state)
        state = state + key.transpose(-1,-2) @ error
        outputs.append(q[:,:,i:i+1]@state)
    return torch.cat(outputs,2)

args = [torch.randn(2,2,T,d,dtype=torch.float64).requires_grad_() for d in (16,16,24,1)]
q,k,v,b = args
inputs = (q,torch.nn.functional.normalize(k,dim=-1),v,b.sigmoid())
a,ref = delta_scan(*inputs),sequential(*inputs)
torch.testing.assert_close(a,ref)
for x,y in zip(torch.autograd.grad(a.square().sum(),args,retain_graph=True),
               torch.autograd.grad(ref.square().sum(),args)):
    torch.testing.assert_close(x,y)
print('Parallel delta outputs and gradients match sequential reference.')

from taijiflow.lm.memory.recent import Recent
from taijiflow.lm.experiments.evaluate import cache_features, bpc
cache = Recent(2,limit=2)
assert not cache.read(1)
cache.observe(2)
assert not cache.read(2)
cache.observe(1)
assert not cache.read(1)
cache.observe(2)
assert cache.read(2)=={1:1}
cache.observe(3)
assert (1,2) in cache.counts and cache.counts[1,2]=={3:1}
assert len(cache.history)==2
data = torch.arange(97)%3
a = cache_features(data)
for n,(hits,total) in a.items():
    assert total[n-1]==0 and hits[n-1]==0
    assert (hits==total).all()
    assert total[n+2]==1
    assert bpc(torch.full((96,),.3),a,n,.5)<bpc(torch.full((96,),.3),a,n,0)
print('Cache eviction, first occurrence and causal counts passed.')

from taijiflow.lm.memory.context import SharedHistory, SuffixMemory
for limit in (1,9,2048):
    ref = SuffixMemory(limit=limit,strength=4.,weight=.5)
    shared = SharedHistory(limit=limit)
    seq = ([2]*20+[1,2]*10+torch.randint(6,(2300,)).tolist())
    for token,target in zip(seq,seq[1:]):
        p = torch.randn(6).double().softmax(0)
        expected = ref.predict(token,p)
        actual = shared.predict(token,p)
        assert torch.equal(actual,expected)
        assert abs(actual.sum().item()-1)<1e-10
        ref.observe(target)
    assert len(shared.history)==shared.capacity
torch.manual_seed(17)
fixed = build('fixed',65)
torch.manual_seed(17)
adaptive = build('adaptive',65)
tokens = torch.randint(65,(2,T))
torch.testing.assert_close(fixed(tokens),adaptive(tokens))
print('Shared history matches separate caches. Initial mixers match.')

# Two width-8 causal convolutions cover exactly 15 input positions at most.
with torch.no_grad():
    short = build('wide',65).eval()
    x = torch.randint(65,(4,T))
    torch.testing.assert_close(short(x)[:,-1],short(x[:,-15:])[:,-1],rtol=1e-4,atol=1e-5)
print('Wide local model respects the 15-character receptive field.')

# Test nonzero tails even without a trained checkpoint.
from taijiflow.lm.models.backbones import fuse_decay,DecayConv
for kind in FLOW_LOCAL:
    net = build(kind,65).eval()
    with torch.no_grad():
        for c in net.modules():
            if isinstance(c,DecayConv):
                c.gain.uniform_(-1.,1.)
        frozen = fuse_decay(net)
        for length in (1,8,17,48,64):
            x = torch.randint(65,(3,length))
            torch.testing.assert_close(net(x),frozen(x))
        if kind=='short_wide':
            changed = x.clone()
            changed[:,:-23] = (changed[:,:-23]+1)%65
            torch.testing.assert_close(net(x)[:,-1],net(changed)[:,-1])
print('Folding and 23-character history checks passed.')
