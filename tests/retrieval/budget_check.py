"""Check eviction accounting, edits, probability updates and exact snapshot replay."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from random import Random
from tools.retrieval.evaluation.dynamic_eval import ask,write,TEACHERS,LABELS,ALIASES
from taijiflow.retrieval.memory.noisy_memory import NoisyMemory


def verify(m):
    assert sum(m._usage.values())==m.used_bytes<=m.feedback_bytes
    assert len(m._age)==sum(len(v) for v in m._records.values())
    assert set(m._records)==set(m._usage)==set(m._counts)==set(m.candidates)
    for alias,rows in m._records.items():
        assert [n for a,n in m._age if a==alias]==list(rows)
        assert sum(map(len,rows.values()))==m._usage[alias]
        counts = {}
        for record in rows.values():
            answer,values = m._unpack(record)
            for label,value in values.items():
                counts.setdefault(label,[0,0])[int(answer!=value)] += 1
        assert m._counts[alias]==counts
        post = m.posterior(alias)
        assert abs(sum(post.values())-1)<1e-12
        assert m.candidates[alias]=={r for r,p in post.items() if r and p>=m.threshold}


def run(policy,path):
    rng = Random(133)
    cities = ('Paris','Rome','Bern','Lima')
    m = NoisyMemory(cities,feedback_bytes=107,policy=policy)
    for name in TEACHERS:
        for label in LABELS[:6]:
            if label==LABELS[0] or rng.random()<.6:
                assert m.add(write(name,label,rng.choice(cities)))
    replica = None
    for i in range(240):
        alias = rng.choice(ALIASES[:4])
        name = rng.choice(TEACHERS)
        value = rng.choice(cities)
        for current in ([m,replica] if replica else [m]):
            if i%9==0:
                current.forget(alias,name)
            else:
                current.teach(ask(name,alias),value)
            if i==102:
                current.add(write(name,LABELS[6],value))
            verify(current)
        if replica:
            assert list(m._age)==list(replica._age)
            assert m.evidence==replica.evidence
            assert m.candidates==replica.candidates
            for a in m.candidates:
                assert m.posterior(a)==replica.posterior(a)
        if i%32==31:
            m.save(path)
            replica = NoisyMemory.load(path)
    assert m.data==replica.data
    raw = json.loads(path.read_text())
    raw['age'].pop()
    path.write_text(json.dumps(raw))
    try:
        NoisyMemory.load(path)
    except ValueError:
        pass
    else:
        raise AssertionError('corrupt order accepted')
    print(policy,'variable length, correction, withdrawal, expansion and replay passed')


if __name__=='__main__':
    with TemporaryDirectory() as folder:
        for policy in ('fifo','balanced','adaptive'):
            run(policy,Path(folder)/'state.json')
    m = NoisyMemory(['Rome','Bern'],feedback_bytes=2)
    m.add(write('Iris','studio','Rome'))
    m.teach(ask('Iris','atelier'),'Rome')
    before = m.evidence
    m.add(write('Iris','workshop','Bern'))
    try:
        m.teach(ask('Iris','atelier'),'Bern')
    except ValueError:
        assert m.evidence==before
    else:
        raise AssertionError('oversize correction accepted')
