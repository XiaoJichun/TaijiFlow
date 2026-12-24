"""Replay histories against the deployed standard-library API."""
from collections import Counter
from taijiflow.retrieval.memory.edit_memory import EditMemory,parse


def check():
    m = EditMemory()
    keep = 'It is not confirmed that Mira was born in Paris.'
    remove = 'It is confirmed that Mira was not born in Paris.'
    assert Counter(parse(keep,False)[1])==Counter(parse(remove,False)[1])
    assert m.add('Mira was born in Paris.')
    assert m.add('Hugo was born in Paris.')
    assert m.add('Mira works in Paris.')
    before = m.data.copy()
    for line in (keep,'Mira was not born in Paris?', 'Mira was not born in Bern.',
                 'It is rumored that Mira was not born in Paris.',
                 'Mira works and lives in Paris.', 'Mira visited Paris.'):
        assert not m.add(line) and m.data==before
    assert m.add(remove)
    assert not m.add(remove)
    assert m.ask('Where was Mira born?') is None
    assert m.ask('Where was Hugo born?')=='Paris'
    assert m.ask('Where does Mira work?')=='Paris'
    assert m.add('Mira was born in Bern.')
    assert not m.add(remove)
    assert m.ask('Where was Mira born?')=='Bern'
    assert EditMemory().ask('Where was Mira born?') is None
    print('Negation scope, stale value, repeated updates and session isolation passed.')


if __name__=='__main__':
    check()
