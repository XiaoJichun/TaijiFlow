"""Counterfactual retraction policies and checks on the deployed answer checkpoint."""
import csv
from collections import Counter
import torch
from taijiflow.retrieval.memory.fact_memory import FactMemory,denied_fact
from taijiflow.retrieval.memory.fact_answer import Assistant,checked,direct,decode
from tools.retrieval.evaluation.fact_answer_eval import episodes
from tools.retrieval.training.fact_answer_train import reply


def test():
    torch.set_num_threads(1)
    assistant = Assistant()
    m = assistant.memory
    m.add('Mira lives in Rome.')
    m.add('Mira works in Rome.')
    m.add('Hugo lives in Rome.')
    for s in ('Mira no longer lives in Lima.', 'Mira no longer lives in Rome?',
              'It is rumored that Mira no longer lives in Rome.'):
        assert not m.add(s)
    assert m.add('Mira no longer lives in Rome.')
    assert not m.add('Mira no longer lives in Rome.')
    assert assistant.answer('Where does Mira live?')=='I do not know.'
    assert assistant.answer('Where does Hugo live?').endswith('Rome.')
    assert assistant.answer('Where does Mira work?').endswith('Rome.')
    assert checked(m,'Where does Mira work?','Rome','They live in Rome.')=='Rome.'
    for verb in ('no longer resides','is not employed'):
        m.add('Mira resides in Rome.')
        assert m.add(f'Mira {verb} in Rome.')
    # Force identical histories before each deletion to isolate the policy.
    with open('fact_denials.csv','w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['case','questions','ignore','clear_slot','match_value'])
        for case in ('stale','current'):
            hits = Counter()
            for r,(positive,negative) in enumerate([
                ('lives','does not live'),('works','no longer works'),('was born','was not born')]):
                q = ('Where does Mira live?','Where does Mira work?','Where was Mira born?')[r]
                for old in ('Paris','Oslo','Dublin','Tokyo'):
                    for new in ('Bern','Milan','Lima','York'):
                        line = f'Mira {negative} in {old if case=="stale" else new}.'
                        target = new if case=='stale' else None
                        for policy in ('ignore','clear_slot','match_value'):
                            mem = FactMemory()
                            mem.add(f'Mira {positive} in {old}.')
                            mem.add(f'Mira {positive} in {new}.')
                            if policy=='clear_slot':
                                (name,_),slot,_ = mem.route(denied_fact(line))
                                mem.data.pop((name,slot),None)
                            if policy=='match_value':
                                mem.add(line)
                            hits[policy] += mem.ask(q)==target
            assert hits['match_value']==48
            out.writerow([case,48,hits['ignore'],hits['clear_slot'],hits['match_value']])
    with open('fact_deployed.csv','w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['stream','questions','direct_exact','checked_exact','value_or_unknown','fallback'])
        for seed in range(3):
            rows = list(episodes(seed))
            scores = Counter()
            for i in range(0,len(rows),32):
                group = rows[i:i+32]
                texts = decode(assistant.model,assistant.chars,[(q,v) for _,_,q,v,_ in group])
                for (_,r,q,v,target),text in zip(group,texts):
                    expected = reply(r,target)
                    answer = checked(m,q,v,text)
                    scores['direct'] += direct(m,q,v)==expected
                    scores['exact'] += answer==expected
                    scores['value'] += answer in (expected,str(target)+'.')
                    scores['fallback'] += v is not None and answer!=text
            assert scores['value']==scores['direct']==len(rows)
            out.writerow([seed,len(rows),scores['direct'],scores['exact'],scores['value'],scores['fallback']])
    print('Retractions, isolation and deployed replies passed')


if __name__=='__main__':
    test()
