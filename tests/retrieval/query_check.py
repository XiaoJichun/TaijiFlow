"""Verify first, middle, last and absent queries, including gradients."""
import torch
from taijiflow.retrieval.models.recall import Recall,V

torch.set_num_threads(1)
torch.manual_seed(47)
for kind in ('slot_gate','slot_taiji'):
    net = Recall(kind).double()
    for n in (1,3,31):
        k = torch.arange(n+1).repeat(4,1)
        k[:,-1] = torch.tensor([0,n//2,n-1,n])
        v = torch.randint(V,k.shape)
        v[:,-1] = V
        def evaluate(fast):
            logits = net(k,v,last_only=fast)
            grads = torch.autograd.grad(logits.square().sum(),tuple(net.parameters()))
            return (logits,*grads)
        torch.testing.assert_close(evaluate(False),evaluate(True),atol=1e-10,rtol=1e-9)
    print(kind,'logits and parameter gradients passed')
