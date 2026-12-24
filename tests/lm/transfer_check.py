"""Independent causality and mixture likelihood checks."""
import math
import torch
from taijiflow.lm.experiments.transfer_eval import variants

torch.set_num_threads(1)
torch.manual_seed(43)
x = torch.randint(5,(3,160))
x[1,:40] = 0
p = torch.randn(3,160,5).softmax(-1)
fixed,squared,adaptive = variants(x,p,8)
torch.testing.assert_close(adaptive.sum(-1),torch.ones_like(x,dtype=torch.float))
for n in (1,3,10,39,110):
    cut = variants(x[:,:n],p[:,:n],8)
    for short,full in zip(cut,(fixed,squared,adaptive)):
        torch.testing.assert_close(short,full[:,:n])


def likelihood(q):
    return q[:,:-1].gather(2,x[:,1:,None]).double().log().sum(1)


expected = torch.logsumexp(torch.stack([likelihood(q) for q in (p,fixed,squared)]),0)-math.log(3)
torch.testing.assert_close(likelihood(adaptive),expected,rtol=0,atol=1e-5)
print('Prefix causality, normalization and Bayesian likelihood checks passed.')
