"""Overwrite after confirmation, eviction, and parity with batch scoring."""
import torch
from taijiflow.lm.memory.compact_address import CONFIRMABLE, memory_for
from taijiflow.lm.memory.addressed import FeedbackStream,correct
from taijiflow.lm.memory.batch import matches
from taijiflow.lm.memory.dual_state import signals

torch.set_num_threads(1)
torch.manual_seed(200)
for mode in CONFIRMABLE:
    m = memory_for(mode)
    assert memoryview(m.entries).nbytes==16384
    keys = [q*m.width+(-1597*q)%m.width for q in range(24)]
    for _ in range(2):
        m.put(keys[0],17)
    assert m.get(keys[0])==17
    m.put(keys[1],18)
    m.put(keys[2],19)
    assert m.get(keys[0])==17
    m.put(keys[0],20)
    assert m.get(keys[0])==20 and not m.confirmed(20)
    for k in keys[3:]:
        m.put(k,21)
    assert m.get(keys[0])==-1
    x = torch.randint(65,(1,4096))
    x[0,:200] = torch.arange(200)%17
    logits = torch.randn(1,4096,65)
    ids,flags = matches(x,mode,logits)
    assert flags.any() and not flags[ids<0].any()
    expected = logits+21*signals(x,logits)[512]
    expected = correct(expected,ids.masked_fill(flags,-1),.5)
    expected = correct(expected,ids.masked_fill(~flags,-1),1.5)
    stream = FeedbackStream(65,m.capacity,21.,.5,compact=mode,strong_bonus=1.5)
    result = torch.stack([stream.step(z,c) for z,c in zip(logits[0],x[0])])
    torch.testing.assert_close(result,expected[0],atol=1e-5,rtol=1e-5)
    print(mode,'passed')

# Three keys in the same bucket. A new odd key replaces the recent
# odd key only in lanes. Confirmation must override the lane preference.
for mode in ('hybrid','lanes'):
    m = memory_for(mode)
    even, odd, _, next_odd = [q*m.width+(-1597*q)%m.width for q in range(4)]
    m.put(even, 0)
    m.put(odd, 64)
    m.put(next_odd, 23)
    assert m.get(even) == (0 if mode == 'lanes' else -1)
    assert m.get(odd) == (-1 if mode == 'lanes' else 64)
    m.put(next_odd, 23)
    m.put(odd, 2)
    assert m.get(next_odd) == 23 and m.confirmed(23)
    m.put(next_odd, 24)
    assert m.get(next_odd) == 24 and not m.confirmed(24)

# Other subgroups can churn without spending the protected record's credit.
m = memory_for('local26')
m.put(0, 64)
m.put(0, 64)
for q in (1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 4, 8, 12, 16):
    m.put(q*m.width + (-1597*q)%m.width, 1)
    value = m.get(0)
    assert value == (-1 if q == 16 else 64)
    assert m.confirmed(value) == (q not in (12,16))

# Churn outside subgroup zero never expires Local26, but bounded28
# must lose confirmation on collision 16 and evict on collision 17.
for mode in ('local26','bounded28'):
    m = memory_for(mode)
    m.put(0, 64)
    m.put(0, 64)
    for count in range(1,101):
        q = 1 + 4*(count % 10)
        m.put(q*m.width + (-1597*q)%m.width, count%65)
        value = m.get(0)
        assert value == (64 if mode=='local26' or count<=16 else -1)
        assert m.confirmed(value) == (mode=='local26' or count<16)

# Bucket zero admits quotient zero to the slow slot. Only another matching
# observation can turn that residency into a trusted prediction.
for mode in ('fixed29', 'tier29'):
    m = memory_for(mode)
    keys = [q*m.width+(-1597*q)%m.width for q in range(32)]
    m.put(0, 17)
    for count,k in enumerate(keys[1:16],1):
        m.put(k, 1)
        v = m.get(0)
        assert v == (17 if count <= (13 if mode=='tier29' else 1) else -1)
        assert not m.confirmed(v)

for revised in (False, True):
    m = memory_for('tier29')
    m.put(0, 17)
    m.put(keys[1], 3)
    m.put(keys[2], 4)
    assert m.get(0) == 17 and not m.confirmed(17)
    value = 18 if revised else 17
    m.put(0, value)
    assert m.get(0) == value and m.confirmed(value) == (not revised)
    for j,k in enumerate(keys[3:],1):
        m.put(k, 9)
        v = m.get(0)
        assert v == (value if j <= (13 if revised else 20) else -1)
        assert m.confirmed(v) == (not revised and j<20)
