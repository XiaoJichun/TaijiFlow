"""Smoke test the shipped weights without any training dependencies."""
from taijiflow.retrieval.memory.fact_memory import FactMemory


def run():
    memory = FactMemory()
    home = 'In which city does Mira live?'
    work = 'What is the workplace of Mira?'
    born = "Where is Mira's birthplace?"
    assert memory.ask(home) is None
    assert memory.add('Mira lives in Paris.')
    assert memory.add('Mira was born in Tokyo.')
    assert memory.add('Mira works in Oslo.')
    assert memory.add('Records confirm that Mira now resides in Bern.')
    assert memory.add('Hugo resides in Rome.')
    prior = memory.data.copy()
    for line in ('It is rumored that Mira lives in Lima.',
                 'Mira lives in Lima?', 'Mira is not employed in Bern.',
                 'Mira is in Rome.', 'Mira visited Berlin.'):
        assert not memory.add(line)
        assert memory.data==prior
    assert memory.ask('Where does Mira study?') is None
    assert memory.ask('Where is Mira today?') is None
    assert [memory.ask(q) for q in (home,work,born)]==['Bern','Oslo','Tokyo']
    assert memory.ask('Where does Hugo live?')=='Rome'
    assert FactMemory().ask(home) is None
    for q in (home,work,born):
        print(q,memory.ask(q))


if __name__=='__main__':
    run()
