"""Endpoint selection and isolation of replay snapshots."""
import torch
from taijiflow.lm.continual.adaptive_merge import select,Reservoir,CAPACITY

torch.set_num_threads(1)
net = torch.nn.Sequential(torch.nn.Embedding(2,1),torch.nn.Linear(1,2))
module = torch.nn.Linear(1,2)
with torch.no_grad():
    net[-1].weight.zero_()
    net[-1].bias.zero_()
    module.weight.zero_()
    module.bias.copy_(torch.tensor([4.,-4.]))
old = [module.weight.detach().clone(),-module.bias.detach().clone()]
bank = Reservoir(42)
for _ in range(CAPACITY):
    bank.add(torch.ones(10,dtype=torch.long))
snapshot = bank.rows.copy()
for _ in range(500):
    bank.add(torch.zeros(10,dtype=torch.long))
assert all(row.eq(1).all() for row in snapshot)
new = torch.zeros(CAPACITY,10,dtype=torch.long)
assert select(net,module,old,snapshot,new,1)==.5
assert torch.count_nonzero(module.bias)==0
with torch.no_grad():
    module.bias.copy_(-old[1])
assert select(net,module,old,snapshot,new,1,.75)==.75
torch.testing.assert_close(module.bias,torch.tensor([2.,-2.]))
assert select(net,module,old,snapshot,new+1,1)==0
torch.testing.assert_close(module.bias,old[1])
print('Replay snapshot, midpoint, fixed interpolation and rollback passed.')
