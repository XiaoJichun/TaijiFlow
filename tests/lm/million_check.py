"""Check identical initialization, temporal support and causal boundaries."""
import torch
from taijiflow.lm.models.million import make,MODELS
from taijiflow.lm.models.backbones import fuse_decay

torch.set_num_threads(1)
nets = {}
for kind in MODELS:
    torch.manual_seed(11)
    net = make(kind,65).eval()
    nets[kind] = net
    x = torch.randint(65,(1,1024))
    with torch.no_grad():
        if kind in ('short_wide','dilated'):
            net[1].mix.conv.gain.fill_(1.)
        ref = net(x)
        torch.testing.assert_close(fuse_decay(net)(x),ref)
        torch.testing.assert_close(net(x[:,:511]),ref[:,:511],atol=3e-5,rtol=1e-5)
    if kind!='transformer':
        width = {'wide':22,'short_wide':30,'dilated':58}[kind]
        z = net[0](x[:,:80]).detach().requires_grad_()
        net[1:](z)[0,-1,0].backward()
        support = z.grad.abs().sum(-1).ne(0).flatten()
        assert not support[:-width].any() and support[-width:].all()
    print(kind,sum(p.numel() for p in net.parameters()))
torch.testing.assert_close(nets['short_wide'].state_dict(),nets['dilated'].state_dict())
print('Matched initialization, prefix, folding and gradient support passed.')
