"""Matched histories for old rules, unordered words and ordered pairs."""
from taijiflow.config import cfg
from collections import Counter
import csv
import json
from random import Random
from taijiflow.retrieval.memory.edit_memory import EditMemory,POLICY,FactMemory,CueRules
from tools.retrieval.training.edit_train import TRAIN,FRAMES,line,train,torch

# Held-out phrasings, including familiar words in new combinations.
HELD = (
    (0,'currently lives in','no longer lives in'),
    (0,'now resides in','does not reside in'),
    (0,"'s residence is","'s residence is not"),
    (1,'currently works in','no longer works in'),
    (1,'is now employed in','is no longer employed in'),
    (1,"'s workplace is","'s workplace is not"),
    (2,'was originally born in','was not originally born in'),
    (2,"'s city of birth is","'s city of birth is not"),
    (2,'was born in the city of','was not born in the city of'),
)
SEEN = ((0,*TRAIN[5]),(1,*TRAIN[6]),(2,*TRAIN[4]))
VERBS = ('lives in','works in','was born in')
ASK = ('Where does {} live?', 'Where does {} work?', 'Where was {} born?')
NAMES = 'Mira Noor Jack Hugo Alice Nina Iris Rosa'.split()
CITIES = 'Oslo York Tokyo London Paris Bern Lima Prague'.split()


# Separate recombinations reserved for evaluation after inspecting HELD.
EXTRA = (
    (0,"'s home is now in","'s home is no longer in"),
    (1,"'s office is now in","'s office is no longer in"),
    (2,"'s birthplace is currently","'s birthplace is not currently"),
)


def trials(seed):
    rng = Random(53200+seed)
    for split,group in [('known',SEEN),('held',HELD),('extra',EXTRA)]:
        for relation,positive,negative in group:
            for name in NAMES:
                old,new = rng.sample(CITIES,2)
                for case,verb,city,frame,want in (
                    ('replace',positive,new,1,new),
                    ('current',negative,old,0,None),
                    ('stale',negative,new,0,old),
                    ('rumor',negative,old,5,old),
                    ('uncertain',positive,new,3,old),
                    ('confirmed_denial',negative,old,1,None),
                    ('scope_keep',positive,old,3,old),
                ):
                    yield split,case,name,relation,old,line(name,verb,city,FRAMES[frame]),want


def evaluate(mem,seed):
    stats = {}
    for split,case,name,r,old,text,want in trials(seed):
        mem.data.clear()
        for verb in VERBS:
            assert mem.add(f'{name} {verb} {old}.')
        mem.add(text)
        actual = mem.ask(ASK[r].format(name))
        other = [mem.ask(q.format(name)) for j,q in enumerate(ASK) if j!=r]
        s = stats.setdefault((split,case),Counter())
        s['questions'] += 1
        s['correct'] += actual==want
        s['wrong_delete'] += actual is None and want is not None
        s['other_changes'] += sum(x!=old for x in other)
    return stats


def run():
    torch.set_num_threads(cfg.experiment.threads)
    with open('edit_results.csv','w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['seed','method','split','case','questions','correct','wrong_delete','other_changes'])
        for seed in range(5):
            for method in ('rules','words','pairs','shared_words','shared_pairs','cue_rules'):
                if method=='rules':
                    mem = FactMemory()
                elif method=='cue_rules':
                    mem = CueRules()
                else:
                    policy = train(seed,method.endswith('pairs'),method.startswith('shared'))
                    if seed==0 and method=='shared_pairs':
                        POLICY.write_text(json.dumps(policy,indent=2)+'\n')
                    mem = EditMemory(policy)
                scores = evaluate(mem,seed)
                for (split,case),s in scores.items():
                    out.writerow([seed,method,split,case,s['questions'],s['correct'],
                                  s['wrong_delete'],s['other_changes']])
                print(seed,method,[s['correct'] for s in scores.values()],flush=True)
                f.flush()


if __name__=='__main__':
    run()
