"""Check online allocation, including evictions from aliases other than the one taught."""
from pathlib import Path
from tempfile import TemporaryDirectory
from taijiflow.retrieval.memory.active_budget import requests
from tests.retrieval.budget_check import verify
from tools.retrieval.evaluation.dynamic_eval import ALIASES,LABELS,TEACHERS,write,ask
from taijiflow.retrieval.memory.noisy_memory import NoisyMemory


def run():
    aliases = ALIASES[:4]
    people = TEACHERS[:8]
    m = NoisyMemory(['Paris','Bern','Oslo','Lima'],feedback_bytes=40,policy='adaptive')
    for i,name in enumerate(people):
        for j,label in enumerate(LABELS[:4]):
            m.add(write(name,label,m.cities[(i*j+i+j)%4]))
    assert not list(requests(m,aliases,['Unknown'],10))
    assert not list(requests(m,aliases,people,0))
    for use_info in (False,True):
        for n in (2,4,20,32):
            batch = requests(m,aliases,people,n,select_person=use_info)
            count = 0
            for i,(alias,name,q) in enumerate(batch):
                assert alias==(aliases[i] if i<len(aliases) else
                               min(aliases,key=lambda a:max(m.posterior(a).values())))
                assert name in people and q==ask(name,alias)
                m.teach(q,m.data[name,LABELS[aliases.index(alias)]])
                count += 1
                verify(m)
            assert count==n
    with TemporaryDirectory() as d:
        path = Path(d)/'m.json'
        m.save(path)
        loaded = NoisyMemory.load(path)
        assert next(requests(m,aliases,people,1))==next(requests(loaded,aliases,people,1))
    # A confident second alias gets the last question only on contradiction.
    for conflict in (False,True):
        v = NoisyMemory(m.cities,feedback_bytes=4352,policy='adaptive')
        for name in people:
            for j,label in enumerate(LABELS[:4]):
                v.add(write(name,label,v.cities[j]))
        for name in people[:6]:
            v.teach(ask(name,aliases[1]),v.cities[0])
        assert v.candidates[aliases[1]]=={LABELS[0]}
        order = []
        for alias,name,q in requests(v,aliases[:2],people,3,verify=True):
            order.append(alias)
            v.teach(q,v.cities[int(conflict and alias==aliases[1])])
        assert order==[aliases[0],aliases[1],aliases[int(conflict)]],order
    # Identical initial evidence ties the aliases. Focus must finish the
    # second alias, then release it as soon as the threshold is crossed.
    v = NoisyMemory(m.cities,feedback_bytes=4352,policy='adaptive')
    for name in people:
        for j,label in enumerate(LABELS[:4]):
            v.add(write(name,label,v.cities[j]))
    order = []
    for alias,name,q in requests(v,aliases[:2],people,8,select_person=False,verify=True,focus=True):
        order.append(alias)
        v.teach(q,v.cities[0])
        if len(order)>=2 and not v.candidates[aliases[1]]:
            assert alias==aliases[1]
    assert len(order)==8 and order[2]==aliases[1] and aliases[0] in order[3:]
    assert all(v.candidates[a] for a in aliases[:2])
    # Four surprises trigger a burst. The first clears on review.
    # The remaining three must each get one retry before focus resumes.
    v = NoisyMemory(m.cities,feedback_bytes=4352,policy='adaptive',error=.15,threshold=.9)
    for name in TEACHERS[:12]:
        for j,label in enumerate(LABELS[:4]):
            v.add(write(name,label,v.cities[j]))
    for alias in aliases:
        for name in people[:6]:
            v.teach(ask(name,alias),v.cities[0])
    order = []
    for i,(alias,name,q) in enumerate(requests(v,aliases,TEACHERS[:12],11,
                                             select_person=False,adaptive=True)):
        order.append(alias)
        v.teach(q,v.cities[int(i!=4)])
    assert order==list(aliases)*2+list(aliases[1:]),order
    tiny = NoisyMemory(m.cities,feedback_bytes=2)
    tiny.add(write('Alice','studio','Bern'))
    tiny.add(write('Bob','workshop','Paris'))
    assert all(n=='Alice' for _,n,_ in requests(tiny,aliases,people,2))
    print('Round budgets, uncached reference, eviction, restore and sparse profiles passed.')


if __name__=='__main__':
    run()
