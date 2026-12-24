"""Exercise all quotient tags, unaligned neighbors and collision expiry."""
from statistics import median
from timeit import repeat
from random import Random
from taijiflow.lm.memory.compact_address import Hybrid, memory_for

for mode in ('hybrid','local26','bounded28','tier29'):
    m = memory_for(mode)
    for key in range(65**3):
        i, tag = m.address(key)
        q = (tag - 1)//65
        assert q*m.width + (i-q*1597)%m.width == key
        m.put(key, 64)
        assert m.get(key) == 64
    for key in range(m.width):
        m.put(key, key%65)
        m.put(key, key%65)
    for key in range(m.width):
        assert m.get(key) == key%65 and m.confirmed(key%65)
    assert len(m.entries) == 16384
m = Hybrid()
m.put(0,0)
m.put(0,0)
for q in range(1,10):
    m.put(q*m.width + (-1597*q)%m.width,64)
    assert m.get(0) == (0 if q<=8 else -1)
    assert m.confirmed(m.get(0)) == (q<8)
rng = Random(23)
seq = rng.choices(range(65), k=4096)


def bench(mode):
    bank = memory_for(mode)
    for token in seq:
        bank.step(token)


for mode in ('renew','dense12','hybrid','local26','bounded28','tier29'):
    print(mode, median(repeat(lambda: bench(mode), number=12, repeat=5))*1e6/(4096*12))
