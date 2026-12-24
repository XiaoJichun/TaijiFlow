import torch
from taijiflow.lm.continual.selection import Bank,cover,representative,signals,CAPACITY,CHUNK

torch.set_num_threads(1)
torch.manual_seed(17)
rows = torch.randint(8,(48,CHUNK+1))
rows[1] = rows[0]
indices = cover(rows,CAPACITY)
assert len(set(indices))==CAPACITY and not {0,1}.issubset(indices)
net = torch.nn.Sequential(torch.nn.Embedding(8,9),torch.nn.Linear(9,8))
m = torch.nn.Linear(9,8)
losses,errors = signals(net,m,rows)
assert torch.isfinite(losses).all()
logits = net(rows[0,:-1])+m(net[0](rows[0,:-1]))
loss = torch.nn.functional.cross_entropy(logits,rows[0,1:])
torch.testing.assert_close(torch.autograd.grad(loss,m.bias)[0],errors[0])
rank = representative(errors,CAPACITY)
assert len(set(rank))==CAPACITY
assert rank[0]==(errors-errors.mean(0)).square().sum(1).argmin()
bank = Bank(7)
bank.replace(rows,rank,1)
old = bank.rows[:8]
bank.replace(rows+10,indices,2)
rows.zero_()
assert all(a is b for a,b in zip(old,bank.rows[:8]))
assert all(int(a.min())>=10 for a in bank.rows[8:])
assert sum(a.element_size()*a.numel() for a in bank.rows)==8208
print('Coverage, gradient identity, ranking and bounded retention passed.')
