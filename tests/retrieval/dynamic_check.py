"""Demonstrate alias learning, ambiguity, feedback rejection and old-slot isolation."""
from taijiflow.retrieval.memory.fact_answer import Assistant


def run():
    assistant = Assistant(use_model=False,edits='dynamic')
    m = assistant.memory
    for fact in ('Mira works in York.',"Mira's studio is in Bern.",
                 "Mira's workshop is in Bern.","Hugo's studio is in Oslo.",
                 "Hugo's workshop is in Paris.","Iris's studio is in London."):
        assert m.add(fact)
    solo = Assistant(use_model=False,edits='dynamic').memory
    assert solo.add("Mira's studio is in Paris.")
    assert solo.suggest("atelier",["Mira"])=="Mira"
    assert solo.teach("Where is Mira's atelier?",'Paris')==1
    assert solo.suggest("atelier",["Mira"]) is None
    alias = 'atelier'
    q = "Where is the atelier of Iris?"
    assert m.teach("Where is Mira's atelier?",'Bern')==2
    assert m.ask(q) is None
    assert m.suggest(alias,['Mira','Iris']) is None
    assert m.suggest(alias,['Mira','Iris','Hugo'],last=True)=='Hugo'
    for question,value in [("Where is Iris's atelier?",'London'),
                           ("Where is Mira's atelier?",'Rome'),
                           ("Where is Hugo's office?",'Oslo')]:
        try:
            m.teach(question,value)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid feedback accepted')
    assert m.ask(q) is None
    assert m.teach("Where is Hugo's atelier?",'Oslo')==1
    print(q,assistant.answer(q))
    assert assistant.answer(q)=="Iris's studio is in London."
    assert not m.add("Iris's atelier is in Lima.")
    assert m.add("Iris's studio is now in Lima.")
    assert not m.add("It is not confirmed that Iris's studio is in Oslo.")
    assert not m.add("Iris's studio is not in London.")
    assert m.ask(q)=='Lima'
    assert m.add("Iris's studio is no longer in Lima.")
    assert m.ask(q) is None
    assert m.add("Mira's design studio is in Paris.")
    assert m.ask("Where is Mira's atelier?")=='Bern'
    assert m.ask("Where does Mira work?")=='York'
    assert m.ask("Where is Mira's design studio?")=='Paris'
    print('Ambiguity, alias, revision, retraction and isolation checks passed.')


if __name__=='__main__':
    run()
