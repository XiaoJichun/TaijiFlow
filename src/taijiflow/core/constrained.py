"""Constrained scalar residuals on a six-bit tree. No third-party packages."""
from taijiflow.config import cfg
from dataclasses import dataclass
from math import inf, isfinite
from random import Random
from statistics import mean


@dataclass(frozen=True)
class Edit:
    address: int
    train: float          # target change after subtracting the previous model
    valid: float          # independent validation target in the same coordinates


@dataclass(frozen=True)
class Guard:
    address: int
    center: float         # reference output minus current output, for unit input
    radius: float


def select(edits, guards, tolerance=cfg.core.constraint_tolerance, budget=cfg.core.constraint_budget, *, allowed=None):
    """Return disjoint updates, () if already satisfied, or None on rejection.

    Only edit addresses can change unless an explicit allowed set is given.
    """
    edits, guards = tuple(edits), tuple(guards)
    scope = {e.address for e in edits} if allowed is None else set(allowed)
    if not edits or type(budget) is not int or not 0 <= budget <= 64 or not isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid request")
    if any(type(a) is not int or not 0 <= a < 64
           for a in (*scope, *(r.address for r in (*edits, *guards)))):
        raise ValueError("invalid address")
    if any(not isfinite(e.train) or not isfinite(e.valid) for e in edits):
        raise ValueError("invalid edit")
    if any(not isfinite(g.center) or not isfinite(g.radius) or g.radius < 0 for g in guards):
        raise ValueError("invalid guard")

    def solve(start, size, prefix, rows, protected):
        # Check every guard even if this subtree needs no new module.
        low = max((g.center-g.radius for g in protected), default=-inf)
        high = min((g.center+g.radius for g in protected), default=inf)
        if low <= 0 <= high and all(abs(e.valid) <= tolerance for e in rows):
            return {0: (0, ())}
        if not rows or not budget:
            return {}
        options = {}
        if low <= high and scope.issuperset(range(start, start+size)):
            delta = min(high, max(low, mean(e.train for e in rows)))
            if all(abs(delta-e.valid) <= tolerance for e in rows):
                options[1] = (size, ((prefix, delta),))
        if size > 1:
            half = size//2
            children = []
            for bit in (0, 1):
                lo = start + bit*half
                children.append(solve(lo, half, prefix+str(bit),
                                      [e for e in rows if lo <= e.address < lo+half],
                                      [g for g in protected if lo <= g.address < lo+half]))
            for i, (a, left) in children[0].items():
                for j, (b, right) in children[1].items():
                    k = i+j
                    if k <= budget and (k not in options or a+b < options[k][0]):
                        options[k] = (a+b, left+right)
        return options

    costs = solve(0, 64, '', edits, guards)
    if not costs:
        return None
    return min((size, k, plan) for k, (size, plan) in costs.items())[2]


def apply(previous, plan):
    if not plan:
        return previous
    return tuple(y + sum(d for p,d in plan if format(a,'06b').startswith(p))
                 for a,y in enumerate(previous))


def check():
    origin = (0.0,)*64
    changes = [Edit(a,d,d) for a,d in [(0,1.),(1,1.),(62,-1.),(63,-1.)]]
    keep = [Guard(a,0,0) for a in range(2,62)]
    assert select(changes,keep,budget=1) is None
    plan = select(changes,keep,budget=2)
    assert plan == (('00000',1.),('11111',-1.))
    updated = apply(origin,plan)
    assert updated == (1.,1.)+(0.,)*60+(-1.,-1.)
    assert apply(updated,select([Edit(0,2,2)],[Guard(0,0,.1)])) is updated
    assert select([Edit(3,-1,1)],[]) is None
    assert select([Edit(4,.12,.12)],[Guard(4,0,.1)]) == (('000100',.1),)
    # A per-step bound alone allows drift. An immutable anchor stops it.
    value = 0.
    for _ in range(10):
        plan = select([Edit(5,.04,.04)],[Guard(5,0,.05),Guard(5,-value,.10)],.001)
        if plan:
            value += plan[0][1]
    assert abs(value-.08)<1e-10
    # One-shot inputs must have the same protection as materialized lists.
    assert select(iter([Edit(0,1,1)]), iter([Guard(0,0,0)])) is None
    assert select(iter(changes), iter(keep), budget=2) == select(changes,keep,budget=2)
    sparse = [Edit(0,1,1), Edit(63,1,1)]
    assert select(sparse,[],budget=1) is None
    assert select(sparse,[],budget=1,allowed=range(64)) == (('',1.),)
    assert select(sparse,[],budget=2) == (('000000',1.), ('111111',1.))
    assert select([Edit(0,0,0)],[],budget=0) == ()
    assert select([Edit(0,0,0)],[Guard(1,1,0)],budget=0) is None
    assert select([Edit(0,1,1), Edit(63,0,0)],[],budget=1) == (('000000',1.),)
    print("Multi-branch, budget, rejection, projection and drift checks passed.")


def sign_masks(edits):
    """Two-sign benchmark only. Group using training data, never validation labels."""
    groups = {}
    for e in edits:
        groups.setdefault(e.train >= 0, []).append(e)
    return [(sum(1 << e.address for e in group), mean(e.train for e in group))
            for group in groups.values()]


def benchmark():
    # Two disjoint ranges of different depths. Reveal one observation per address.
    for shuffled in (False,True):
        counts, masks = [], []
        for seed in range(cfg.core.constraint_seeds):
            rng = Random(seed)
            addresses = list(range(64))
            if shuffled:
                # Pair both layouts with exactly the same training and validation noise.
                Random(1000+seed).shuffle(addresses)
            edits = [Edit(a,d+rng.uniform(-.01,.01),d+rng.uniform(-.01,.01))
                     for i,a in enumerate(addresses[:12]) for d in [1. if i<8 else -1.]]
            guards = [Guard(a,0,.02) for a in addresses[12:]]
            plan = select(edits,guards,budget=12)
            assert plan is not None
            out = apply((0.,)*64, plan)
            assert all(abs(out[a]-(1 if i<8 else -1)) <= .011
                       for i,a in enumerate(addresses[:12]))
            assert all(out[a]==0 for a in addresses[12:])
            assert (select(edits,guards,budget=4) is not None) == (len(plan)<=4)
            baseline = sign_masks(edits)
            masked = [sum(d for mask,d in baseline if mask & (1 << a)) for a in range(64)]
            assert all(abs(masked[e.address]-e.valid) <= .05 for e in edits)
            assert all(masked[g.address]==0 for g in guards)
            assert all(abs(masked[a]-(1 if i<8 else -1)) <= .011
                       for i,a in enumerate(addresses[:12]))
            masks.append(len(baseline))
            counts.append(len(plan))
        print("shuffled" if shuffled else "aligned", "mean modules", mean(counts),
              "accepted with budget 4", sum(k<=4 for k in counts), f"/{cfg.core.constraint_seeds}", "sign-mask mean modules", mean(masks))


if __name__ == '__main__':
    check()
    benchmark()
    # One conflicting guard among n equally weighted old examples.
    for n in (1,64,1024):
        delta = 1/(1+10/n)
        print(f'n={n} weighted delta={delta:.5f} old mean MSE={delta**2/n:.6f}')
