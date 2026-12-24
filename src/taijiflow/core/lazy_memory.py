"""Lazy Haar state for hard, prefix-controlled permutations. Exact reference test."""
from taijiflow.config import cfg
from fractions import Fraction as F
from random import Random

from taijiflow.core.verify import inverse, haar, move


class Memory:
    def __init__(self, coefficients, rates):
        if len(coefficients)!=64 or len(rates)!=7:
            raise ValueError("expected 64 coefficients and 7 decay rates")
        self.c = list(coefficients)
        self.rates = tuple(rates)
        self.last = [0]*64
        self.time = 0
        self.address = list(range(64))

    def step(self, prefix=0, depth=0, line=None):
        if line is not None:
            if not (0 <= depth < line <= 6 and 0 <= prefix < 2**depth):
                raise ValueError("invalid action")
            mask = 1 << (6-line)
            for a in range(prefix << (6-depth), (prefix+1) << (6-depth)):
                if not a & mask:
                    self.address[a], self.address[a^mask] = self.address[a^mask], self.address[a]
        self.time += 1

    def path(self, a, depth):
        if not 0 <= a < 64 or not 0 <= depth <= 6:
            raise ValueError("invalid read")
        physical = self.address[a]
        for j in range(depth+1):
            i = 0 if j == 0 else (1 << (j-1)) + (physical >> (7-j))
            self.c[i] *= self.rates[j] ** (self.time-self.last[i])
            self.last[i] = self.time
            sign = 1-2*((physical >> (6-j)) & 1)
            yield i, sign

    def read(self, a, depth=6):
        return sum(sign*self.c[i] for i,sign in self.path(a,depth))

    def write(self, a, value, gate):
        delta = gate*(value-self.read(a))
        for j,(i,sign) in enumerate(self.path(a,6)):
            self.c[i] += sign*delta/(64 if j==0 else 1 << (7-j))


if __name__ == '__main__':
    rng = Random(cfg.core.lazy_seed)
    rates = [F(20-j,21) for j in range(7)]
    dense = haar([F(i) for i in range(64)])
    mem = Memory(dense,rates)
    for t in range(cfg.core.lazy_steps):
        line = rng.randint(1,6)
        depth = rng.randrange(line)
        prefix = rng.randrange(2**depth)
        dense = [v*rates[i.bit_length()] for i,v in enumerate(dense)]
        if t%3:
            mem.step(prefix,depth,line)
            dense = move(dense,line,F(1),prefix,depth)
        else:
            mem.step()
        x = inverse(dense)
        a = rng.randrange(64)
        for k in range(7):
            n = 64 >> k
            lo = (a//n)*n
            assert mem.read(a,k) == sum(x[lo:lo+n])/n
        b = rng.randrange(64)
        target, gate = F(rng.randrange(64)), F(rng.randint(0,4),4)
        mem.write(b,target,gate)
        x[b] += gate*(target-x[b])
        dense = haar(x)
    assert [mem.read(i) for i in range(64)] == x
    print("128 lazy updates match dense Haar at all read depths and final addresses.")
