"""Exhaustive address identity and stream tests."""
from taijiflow.lm.memory.addressed import FeedbackStream,correct
from taijiflow.lm.memory.compact_address import Compact,MODES,compact_lookup
from taijiflow.lm.memory.dual_state import signals
import torch

torch.set_num_threads(1)
gen = torch.Generator().manual_seed(35)
x = torch.randint(65,(1,4096),generator=gen)
x[:,100:170] = x[:,:70]
base = torch.randn(1,x.size(1),65,generator=gen)
context = base+21*signals(x,base)[512]
for mode in MODES:
    m = Compact(mode)
    assert len(m.entries)*m.entries.itemsize==16384
    for key in range(65**3):
        bucket,tag = m.address(key)
        q = tag//65-1
        assert q*m.width+(bucket-q*1597)%m.width==key
        assert tag+64<8192
    truth = {}
    for i in range(65**3):
        m.put(i,i%65)
        assert m.get(i)==i%65
    for i in range(65**3):
        assert m.get(i) in (-1,i%65)
    ids = compact_lookup(x,mode)
    for j in range(2,x.size(1)):
        key = tuple(x[0,j-2:j+1].tolist())
        if ids[0,j]>=0:
            assert truth[key]==ids[0,j]
        if j+1<x.size(1):
            truth[key]=x[0,j+1].item()
    stream = FeedbackStream(65,8192,21.,1.1,compact=mode)
    result = torch.stack([stream.step(z,t) for z,t in zip(base[0],x[0])])
    torch.testing.assert_close(result,correct(context,ids,1.1)[0],atol=1e-5,rtol=1e-5)
    print(mode,'passed')
