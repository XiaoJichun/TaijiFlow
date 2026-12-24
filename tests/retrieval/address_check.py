"""Check analytic probability transport and bounded history."""
import math
import torch
from taijiflow.retrieval.models.address_flow import AddressFlow,K,V
from taijiflow.retrieval.models.routing import sample,alias_map

torch.set_num_threads(1)
gen = torch.Generator().manual_seed(81)
flow,bayes,vote = [AddressFlow(mode=m) for m in ('flow','bayes','bounded_vote')]
for _ in range(12):
    k,v,y,_ = sample(gen,alias_map(11),128,8,'seen')
    start = flow.state.clone()
    for m in (flow,bayes,vote):
        m.update(k,v,y,retention=.5)
    torch.testing.assert_close(flow.state.softmax(1),bayes.state)
    # Constant evidence over a unit interval starting from discounted logits.
    base = start*.5
    speed = flow.state-base
    path = lambda t: (base+t*speed).softmax(1)
    p = path(.5)
    derivative = (path(.50001)-path(.49999))/.00002
    torch.testing.assert_close(derivative,p*(speed-(p*speed).sum(1,keepdim=True)))
    assert vote.state.max()==0 and vote.state.min()>=-math.log(K)/math.log(.9*V)
print('Transport, probability update and evidence bounds passed.')
