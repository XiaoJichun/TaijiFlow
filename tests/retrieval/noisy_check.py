"""Test recovery, evidence replacement, snapshot isolation and persistence."""
from pathlib import Path
from tempfile import TemporaryDirectory
from taijiflow.retrieval.memory.noisy_memory import NoisyMemory


def run():
    cities = ('Paris','Oslo','Rome','Bern')
    m = NoisyMemory(cities)
    names = ('Mira','Hugo','Noor','Rosa','John','Lina')
    for name in names:
        assert m.add(f"{name}'s studio is in Paris.")
        assert m.add(f"{name}'s workshop is in Oslo.")
    assert m.add('Hugo works in Rome.')
    assert m.add("Lina's studio is in Bern.")
    question = "Where is Lina's atelier?"
    alias = 'atelier'
    def teach(name,answer):
        return m.teach(f"Where is {name}'s atelier?",answer)
    for name in names[:3]:
        teach(name,'Oslo')
    assert m.ask(question)=='Oslo'
    before = m.posterior(alias)
    for _ in range(10):
        teach('Mira','Oslo')
    assert m.posterior(alias)==before
    for name in names[:2]:
        teach(name,'Paris')
    assert m.ask(question) is None
    teach('Noor','Paris')
    assert m.ask(question)=='Bern'
    assert m.suggest(alias,names) not in names[:3]
    before = m.posterior(alias)
    assert m.add("Mira's studio is now in Rome.")
    assert m.posterior(alias)==before
    assert m.ask("Where is Mira's atelier?")=='Rome'
    assert m.add("John's clinic is in Bern.")
    assert m.ask(question)=='Bern'
    assert m.add("Emma's studio is in Rome.")
    assert teach('Emma','Rome')=='studio'
    try:
        teach('Emma','Dublin')
    except ValueError:
        pass
    else:
        raise AssertionError('out-of-domain answer accepted')
    with TemporaryDirectory() as directory:
        path = Path(directory)/'session.json'
        m.save(path)
        loaded = NoisyMemory.load(path)
        assert loaded.posterior(alias)==m.posterior(alias)
        assert loaded.data==m.data and loaded.evidence==m.evidence
        assert loaded.ask(question)=='Bern' and loaded.ask('Where does Hugo work?')=='Rome'
        for name in (*names[:3],'Emma'):
            assert loaded.forget(alias,name)
        assert loaded.ask(question) is None
        assert loaded.ask("Where is Lina's studio?")=='Bern'
        loaded.save(path)
        assert NoisyMemory.load(path).ask(question) is None
        assert m.ask(question)=='Bern'
    print('Recovered wrong binding, deduplicated feedback, reloaded and forgot evidence.')


if __name__=='__main__':
    run()
