"""Test the blocked recurrence against independent streaming evaluation."""
import torch
from taijiflow.lm.memory.dual_state import MODES, signals, Readout, WIDTH

torch.manual_seed(13)
torch.set_num_threads(1)
with torch.no_grad():
    x = torch.randint(65,(2,517))
    h = torch.randn(2,517,WIDTH)
    base = torch.randn(2,517,65)
    states = signals(x,base)
    for mode in MODES:
        layer = Readout(65,mode)
        assert torch.equal(layer(h,base,states),base)
        layer.gate.weight.normal_(std=.1)
        layer.bias.weight.normal_(std=.1)
        expected = layer(h,base,states)
        cache = None
        sequential = []
        for j in range(x.size(1)):
            y,cache = layer.step(h[:,j],base[:,j],x[:,j],cache)
            sequential.append(y)
        torch.testing.assert_close(torch.stack(sequential,1),expected,atol=5e-6,rtol=1e-5)
        for j in (1,127,128,129,512):
            prefix = layer(h[:,:j],base[:,:j],signals(x[:,:j],base[:,:j]))
            torch.testing.assert_close(prefix,expected[:,:j],atol=5e-6,rtol=1e-5)
    print('Identity, prefix isolation and streaming parity passed.')

from taijiflow.lm.memory.dual_state import ScalarFeedback
for g in ((0.,21.),(-.3,21.),(3.,0.)):
    reader = ScalarFeedback(*g)
    y = reader(base,states)
    cache = None
    steps = []
    for j in range(x.size(1)):
        q,cache = reader.step(base[:,j],x[:,j],cache)
        steps.append(q)
    torch.testing.assert_close(torch.stack(steps,1),y,atol=5e-6,rtol=1e-5)
print('Scalar feedback parity passed.')
restored = ScalarFeedback()
restored.load_state_dict(reader.state_dict())
torch.testing.assert_close(restored(base,states),reader(base,states))
