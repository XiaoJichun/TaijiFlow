"""Paired leave-combinations-out controls. Run uv run --locked tools/run.py core composition."""
from taijiflow.config import cfg
from random import Random
from statistics import mean


def fit(rows, n, ordered):
    # Cyclic coordinate descent on two categorical effects, or tied effects.
    a, b = [0.0]*n, [0.0]*n
    by_first = [[] for _ in a]
    by_second = [[] for _ in b]
    for (i, j), y in rows:
        by_first[i].append((j, y))
        by_second[j].append((i, y))
    for _ in range(cfg.core.composition.iterations):
        change = 0.0
        for i in range(n):
            if ordered:
                r = by_first[i]
                new = sum(y-b[j] for j,y in r)/len(r)
            else:
                # The coefficient of a[i] on a diagonal observation is two.
                r = by_first[i]+by_second[i]
                new = (sum(y if i==j else y-a[j] for j,y in r)
                       / sum(2 if i==j else 1 for j,y in r))
            change = max(change, abs(new-a[i]))
            a[i] = new
        if ordered:
            for j, r in enumerate(by_second):
                new = sum(y-a[i] for i,y in r)/len(r)
                change = max(change, abs(new-b[j]))
                b[j] = new
        if change < cfg.core.composition.tolerance:
            break
    else:
        raise AssertionError("fit did not converge")
    return lambda i,j: a[i]+(b[j] if ordered else a[j])


def trial(n, seed, mode):
    rng = Random(seed)
    a, b = [[rng.gauss(0,1) for _ in range(n)] for _ in range(2)]
    noise = {(i,j):rng.gauss(0,cfg.core.composition.noise) for i in range(n) for j in range(n)}
    truth = {(i,j):a[i]+b[j] for i,j in noise}
    if mode == 'symmetric':
        truth = {(i,j):a[i]+a[j] for i,j in noise}
    elif mode == 'shuffled':
        values = list(truth.values())
        Random(cfg.core.composition.shuffle_seed_offset+seed).shuffle(values)
        truth = dict(zip(truth, values))
    # Randomly relabel a cyclic split. Every factor appears on both sides.
    order = list(range(n))
    rng.shuffle(order)
    test = {k for k in truth if 1 <= (order[k[0]]-order[k[1]]) % n <= n//4}
    train = [(k,y+noise[k]) for k,y in truth.items() if k not in test]
    assert len(test)==n*n//4 and all((j,i) not in test for i,j in test)
    first = [mean(y for (i,j),y in train if i==idx) for idx in range(n)]
    default = mean(y for k,y in train)
    observed = dict(train)
    models = [lambda i,j:default, lambda i,j:observed[j,i], lambda i,j:first[i],
              fit(train,n,False), fit(train,n,True)]
    assert all(abs(models[3](i,j)-models[3](j,i))<1e-12 for i,j in truth)
    return [mean((model(i,j)-truth[i,j])**2 for i,j in sorted(test))
            for model in models]


if __name__ == '__main__':
    print("n mode   pair-fallback  reverse  first-only   symmetric   ordered  (MSE)")
    for n in cfg.core.composition.sizes:
        for mode in ('ordered','symmetric','shuffled'):
            runs = [trial(n,seed,mode) for seed in range(cfg.core.composition_seeds)]
            print(n, mode, *(f'{mean(c):.5f}' for c in zip(*runs)))
