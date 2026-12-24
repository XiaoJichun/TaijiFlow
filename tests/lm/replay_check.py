import torch
from taijiflow.lm.experiments.replay_eval import evidence,blend,read,groups,calibrate

torch.manual_seed(42)
torch.set_num_threads(1)
x = torch.randint(5,(2,250))
x[0,:20] = 0
p = torch.randn(2,250,5).softmax(-1)
events = evidence(x)
bins = groups(x,events)
assert bins[0,:7].tolist()==[0,0,0,1,2,3,4]
levels = [8,64,16,8,2]
out = read(p,x,levels,events)
for b,mass in enumerate(levels):
    torch.testing.assert_close(out[bins==b],blend(p,events,mass)[bins==b])
torch.testing.assert_close(out.sum(-1),torch.ones_like(x,dtype=torch.float))
for end in (1,3,11,171):
    a = x[:,:end]
    torch.testing.assert_close(out[:,:end],read(p[:,:end],a,levels,evidence(a)))
fixed,fit = calibrate(p,x,x.roll(-1,1))
assert fit[0]==fixed
print('Match length, prefix causality, normalization and per-group equivalence passed.')
