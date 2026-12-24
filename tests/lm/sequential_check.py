"""Check bounded storage and exact stage weighting."""
import torch
from taijiflow.lm.continual.sequential_head import Reservoir,CAPACITY,CHUNK,consolidate

banks = [Reservoir(92),Reservoir(92)]
for i in range(2000):
    x = torch.full((CHUNK+1,),i%65)
    for bank in banks:
        bank.add(x)
        assert len(bank.rows)==min(i+1,CAPACITY)
    x.fill_(222)
for a,b in zip(*[bank.rows for bank in banks]):
    assert a.dtype==torch.uint8 and a.max()<65 and torch.equal(a,b)
for _ in range(50):
    assert torch.equal(banks[0].draw(),banks[1].draw())
net = torch.nn.Linear(2,3)
old = [torch.zeros_like(p) for p in net.parameters()]
before = [p.detach().clone() for p in net.parameters()]
consolidate(net,old,2)
for p,q in zip(net.parameters(),before):
    torch.testing.assert_close(p,q/3)
print('Reservoir storage, reproducibility and merge weighting passed.')
