"""Exercise old/new snapshots and compare against full-history recomputation."""
import json
import math
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from tools.retrieval.evaluation.dynamic_eval import LABELS,TEACHERS,ask,write
from taijiflow.retrieval.memory.noisy_memory import NoisyMemory
from tools.retrieval.evaluation.packed_eval import reference,word


def check(k,folder):
    cities = ['Town'+word(i) for i in range(k)]
    rng = Random(700+k)
    m = NoisyMemory(cities,unknown_prior=.3)
    assert m.add('Mira lives in Rome.')
    assert m.add(write('Mira','studio','London'))
    expected = {}
    alias = 'atelier'
    # Grow the label address space out of alphabetical order.
    for step in range(200):
        name = rng.choice(TEACHERS)
        label = rng.choice(LABELS[:min(16,step//10+1)])
        value = cities[-1] if step==0 else rng.choice(cities)
        assert m.add(write(name,label,value))
        if step%5==4:
            assert m.forget(alias,name)==(expected.pop(name,None) is not None)
        else:
            ans = value if step%3==0 else rng.choice(cities)
            expected[name] = (ans,m.snapshot(name))
            m.teach(ask(name,alias),ans)
        ref = reference(m,alias,expected)
        actual = m.posterior(alias)
        assert all(math.isclose(ref[r],actual[r],abs_tol=1e-12,rel_tol=1e-12) for r in ref)
        assert m.evidence.get(alias,{})==expected
        if step%25==24:
            for legacy in (True,False):
                m.save(folder/'current.json',legacy=legacy)
                loaded = NoisyMemory.load(folder/'current.json')
                assert loaded.data==m.data and loaded.candidates==m.candidates
                assert loaded.posterior(alias)==actual and loaded.evidence==m.evidence
                assert loaded.suggest(alias,TEACHERS)==m.suggest(alias,TEACHERS)
                m = loaded
    path = folder/'current.json'
    state = json.loads(path.read_text())
    for bad in ('', '00','0000','ff'*(len(m.labels)+2)*m._width):
        state['evidence'][alias]['Mira'] = bad
        path.write_text(json.dumps(state))
        try:
            NoisyMemory.load(path)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid evidence accepted')
    print(k,'cities: replacement, deletion, posterior, v1/v2 migration and invalid snapshots passed')


if __name__=='__main__':
    with TemporaryDirectory() as directory:
        for count in (4,255,256,300):
            check(count,Path(directory))
