"""Check slope signs, cancellation, and deterministic shuffle control."""
import copy
import torch
from taijiflow.lm.continual.parameter_merge import coefficients,merge

torch.set_num_threads(1)
torch.manual_seed(44)
d = torch.tensor([1.,1.,1.,0.,-1.,1.])
g = torch.tensor([1.,-1.,1.,1.,1.,0.])
h = torch.tensor([1.,-1.,-2.,1.,1.,0.])
torch.testing.assert_close(coefficients(d,g,h,2),torch.tensor([.5,1.,.75,.75,1.,.75]))
net = torch.nn.Sequential(torch.nn.Embedding(8,7),torch.nn.Linear(7,8))
model = torch.nn.Linear(7,8)
past = [p.detach().clone()-.1 for p in model.parameters()]
data = torch.randint(8,(10,13))
copies = [copy.deepcopy(model) for _ in range(3)]
means = [merge(net,m,past,list(data[:5].byte()),data[5:],1,shuffle=i>0)
         for i,m in enumerate(copies)]
assert max(means)-min(means)<1e-6
torch.testing.assert_close(copies[1].state_dict(),copies[2].state_dict())
assert not torch.equal(copies[0].weight,copies[1].weight)
for m in copies:
    for p,a in zip(m.parameters(),past):
        assert ((p-a>=.049999)&(p-a<=.100001)).all()
print('Signs, cancellation, bounds and shuffle passed.')

from taijiflow.lm.continual.sequential_head import learn
stream = torch.randint(8,(4,4,13))
def trained(n,avg):
    m = copy.deepcopy(model)
    learn(net,m,stream[:n],None,average_last=avg)
    return torch.nn.utils.parameters_to_vector(m.parameters())

torch.testing.assert_close(trained(4,2),(trained(3,0)+trained(4,0))/2)
torch.testing.assert_close(trained(4,1),trained(4,0))
print('Trailing average matches independently trained prefixes.')
