"""Exact arithmetic checks and a controlled address-change experiment."""
from fractions import Fraction as F
from random import Random


def haar(x):
    if len(x) == 1:
        return x
    pairs = list(zip(x[::2], x[1::2]))
    return haar([(a+b)/2 for a,b in pairs]) + [(a-b)/2 for a,b in pairs]


def inverse(c):
    if len(c) == 1:
        return c
    n = len(c)//2
    return [v for a,b in zip(inverse(c[:n]), c[n:]) for v in (a+b, a-b)]


def move(c, j, g, prefix=0, depth=0):
    """Within a prefix, flip line j (1=MSB), with mixing strength g."""
    assert 0 <= depth < j <= 6 and 0 <= prefix < 2**depth
    out = c.copy()
    for level in range(j, 7):
        start = 1 << (level-1)
        for i in range(start, 2*start):
            if (i-start) >> (level-1-depth) != prefix:
                continue
            target = -c[i] if level == j else c[i ^ (1 << (level-1-j))]
            out[i] += g*(target-c[i])
    return out


def flip(x, j):
    return [x[i ^ (1 << (6-j))] for i in range(64)]


def mse(x, y):
    return sum((a-b)**2 for a,b in zip(x,y))/len(x)


if __name__ == "__main__":
    rng = Random(42)
    x = [F(rng.randrange(-100,101)) for _ in range(64)]
    c = haar(x)
    assert inverse(c) == x
    for j in range(1,7):
        y = flip(x,j)
        assert move(c,j,F(1)) == haar(y)
        assert move(move(c,j,F(1)),j,F(1)) == c
        for g in (F(0), F(1,4), F(1,2), F(1)):
            z = inverse(move(c,j,g))
            assert z == [(1-g)*a+g*b for a,b in zip(x,y)]
            assert sum(z) == sum(x)
    print("All six line changes, inverse, soft mixing and sum checks passed.")
    # The oracle changes all addresses at each step. No model is trained.
    truth = x
    states = {g:c for g in (F(0), F(1,2), F(99,100), F(1))}
    for t in range(1,65):
        j = (t-1)%6+1
        truth = flip(truth,j)
        states = {g:move(s,j,g) for g,s in states.items()}
        if t in (1,6,64):
            print(t, {str(g):round(float(mse(inverse(s),truth)),4)
                      for g,s in states.items()})
    # A local change affects just one pair. Global transport corrupts other pairs.
    local = x.copy()
    local[0], local[1] = x[1], x[0]
    print("Local swap MSE, static vs global:",
          float(mse(x,local)), float(mse(inverse(move(c,6,F(1))),local)))
    for j in range(1,7):
        for depth in range(j):
            for prefix in range(2**depth):
                expected = [v if i >> (6-depth) != prefix else x[i ^ (1 << (6-j))]
                            for i,v in enumerate(x)]
                assert inverse(move(c,j,F(1),prefix,depth)) == expected
    print("All 120 prefix-controlled flips passed. Local MSE:",
          float(mse(inverse(move(c,6,F(1),0,5)), local)))
    for address in range(64):
        delta = F(17, 3)
        changed = c.copy()
        changed[0] += delta / 64
        for j in range(1,7):
            prefix = address >> (7-j)
            sign = 1 - 2*((address >> (6-j)) & 1)
            changed[(1 << (j-1)) + prefix] += sign*delta / (1 << (7-j))
        expected = x.copy()
        expected[address] += delta
        assert inverse(changed) == expected
    print("All 64 isolated writes passed.")
