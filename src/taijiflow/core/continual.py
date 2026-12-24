"""Synthetic sequential regression. Run with uv run --locked tools/run.py core continual (stdlib only)."""
from taijiflow.config import cfg
from dataclasses import dataclass
from statistics import mean
from random import Random


def base(a, x):
    return (1 + (a % 7)/8)*x + a/64


@dataclass(frozen=True)
class Patch:
    prefix: str
    slope: float


def predict(model, a, x, route=None):
    bits = format(a if route is None else route, '06b')
    return base(a,x) + x*sum(p.slope for p in model if bits.startswith(p.prefix))


def mse(model, rows, wrong=False):
    return mean((predict(model,a,x,a^8 if wrong else a)-y)**2 for a,x,y in rows)


def fit(model, train, prefix):
    # Least squares on residuals, with a frozen previous predictor.
    slope = sum(x*(y-predict(model,a,x)) for a,x,y in train)/sum(x*x for _,x,_ in train)
    return model + (Patch(prefix,slope),)


def choose(model, train, valid, anchors, budget=cfg.core.anchor_budget):
    # Enumerate the common ancestors of all observed changes.
    paths = [format(a,'06b') for a,_,_ in train]
    for k in range(6,-1,-1):
        p = paths[0][:k]
        if not all(s.startswith(p) for s in paths):
            continue
        candidate = fit(model, train, p)
        if mse(candidate,valid) < mse(model,valid) and mse(candidate,anchors) <= budget:
            return candidate
    return model


def run(seed):
    rng = Random(seed)
    slopes = [0.0]*8
    def rows(groups, offsets, xs):
        return [(8*g+i,x,base(8*g+i,x)+slopes[g]*x)
                for g in groups for i in offsets for x in xs]
    order = list(range(8))
    rng.shuffle(order)
    scoped = shared = ()
    flat = [0.0]*8
    before = []
    results = []
    for t,g in enumerate(order[:6]):
        # Old references exclude the deliberately changed group.
        others = [i for i in range(8) if i != g]
        anchors = rows(others,[2],[1.0])
        old = rows(others,range(8),[-2.5, 3.5])
        slopes[g] = rng.choice([-1,1])*rng.uniform(.5,1.5)
        train = rows([g],[0,5],[-1,2])
        valid = rows([g],[3],[1.5])
        new = rows([g],[1,4,6,7],[-2.5,3.5])
        # An explicit group ID and a table with one coefficient per group.
        flat[g] = fit((),train,'')[-1].slope
        def flat_mse(data):
            return mean((base(a,x)+flat[a//8]*x-y)**2 for a,x,y in data)
        before.append(scoped)
        corrupted = [(a,x,2*predict(scoped,a,x)-y) for a,x,y in train]
        assert choose(scoped,corrupted,valid,anchors) == scoped
        scoped = choose(scoped, train, valid, anchors)
        shared = fit(shared, train, '')
        assert len(scoped)==t+1 and scoped[-1].prefix==format(g,'03b')
        assert scoped[:-1]==before[-1] and mse(scoped,old)<1e-20
        assert mse(scoped,new)<1e-20
        results.append((mse((),new),mse(shared,new),mse(shared,old),
                        mse(scoped,new),mse(scoped,old),mse(scoped,old,True),flat_mse(new),flat_mse(old)))
    # Undo the last version, then disable all patches.
    assert mse(scoped[:-1],new)>0
    assert all(predict((),a,1)==base(a,1) for a in range(64))
    return results


if __name__ == '__main__':
    scores = [r for seed in range(cfg.core.continual_seeds) for r in run(seed)]
    for name, values in zip(['base/new','shared/new','shared/old','prefix/new',
                             'prefix/old','prefix/old with wrong route','flat/new','flat/old'], zip(*scores)):
        print(f'{name:30} {mean(values):.6f}')
