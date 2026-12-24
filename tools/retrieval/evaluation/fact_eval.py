"""Held-out phrasing and interleaved updates, using the production text interface."""
from taijiflow.config import cfg
import csv
import json
from random import Random
from taijiflow.retrieval.memory.fact_memory import FactMemory,WEIGHTS,parse
from tools.retrieval.training.fact_train import FACTS,QUESTIONS,PREFIXES,train,torch

HELD = (
    ('{n} currently lives in {c}', '{n} now resides in {c}', '{n} calls {c} home'),
    ('{n} currently works in {c}', '{n} now has an office in {c}', '{n} is now employed in {c}'),
    ('{n} was originally born in {c}', 'The birthplace of {n} is {c}', '{n} first came into the world in {c}'))
ASK = (
    ('In which city does {n} live?', "Where is {n}'s home?", 'What is the residence of {n}?'),
    ('In which city does {n} work?', "Where is {n}'s office?", 'What is the workplace of {n}?'),
    ('In which city was {n} born?', "Where is {n}'s birthplace?", 'What is the city of birth of {n}?'))
PEOPLE = 'Mira Soren Rika Zeno Nina Iris Noam Omar Luis David May Hugo Luke Alan Rosa Yara'.split()
CITIES = 'Paris Tokyo Bern Oslo Prague Dublin Cairo Berlin Madrid Boston Sydney Milan Lima Vienna London York'.split()


EXTRA = (
    ("The home of {n} is in {c}", "{n} resides in {c} at present"),
    ("The workplace of {n} is in {c}", "{n} works in {c} today"),
    ("{n} was born in the city of {c}", "The city of birth of {n} is {c}"))
EXTRA_ASK = (
    ("Which city is home for {n}?", "What city does {n} live in?"),
    ("Which city is the workplace of {n}?", "What city does {n} work in?"),
    ("What city was {n} born in?", "Can you name the birthplace of {n}?"))


def stream(seed,statements=HELD,questions=ASK):
    rng = Random(33200+seed)
    oracle = {}
    def question(key):
        name,r = key
        return rng.choice(questions[r]).format(n=name)
    keys = [(p,r) for p in PEOPLE for r in range(3)]
    for _ in range(4):
        rng.shuffle(keys)
        for key in keys:
            name,r = key
            phrase = rng.choice(statements[r])
            value,draft = rng.sample([c for c in CITIES if c!=oracle.get(key)],2)
            def say(city,valid):
                body = phrase.format(n=name,c=city)
                prefix = rng.choice(PREFIXES[:3] if valid else PREFIXES[3:])
                if prefix!='{}.' and body.startswith('The '):
                    body = 'the '+body[4:]
                return prefix.format(body)
            if key not in oracle:
                yield say(draft,False),question(key),None,'missing'
            old = key in oracle
            oracle[key] = value
            yield say(value,True),question(key),value,'revision' if old else 'first'
            yield say(draft,False),question(key),value,'conflict'
            other = (name,(r+1)%3)
            if other in oracle:
                yield None,question(other),oracle[other],'other'
        for key in keys:
            yield None,question(key),oracle[key],'snapshot'


def evaluate(weights,events):
    mem = FactMemory(weights)
    blind = {}
    lexical = {}
    scores = {}
    for line,query,expected,case in events:
        if line:
            mem.add(line)
            (person,city),words = parse(line,False)
            blind[person] = city
            lexical.setdefault(person,[]).append((set(words),city))
        (person,),words = parse(query,True)
        best = max(reversed(lexical[person]),key=lambda pair:len(pair[0].intersection(words)))
        hits = scores.setdefault(case,[0]*4)
        for i,pred in enumerate((mem.ask(query),blind[person],best[1])):
            hits[i] += pred==expected
        hits[3] += 1
    return scores


def run():
    torch.set_num_threads(cfg.experiment.threads)
    assert not set(sum(ASK,())).intersection(sum(QUESTIONS,()))
    assert not set(sum(HELD,())).intersection(sum(FACTS,()))
    with open('fact_results.csv','w',newline='') as f:
        wr = csv.writer(f,lineterminator='\n')
        wr.writerow(['seed','method','split','case','learned','last','overlap','queries'])
        for seed in range(8):
            for method in ('raw','centered','filter_only','filtered'):
                weights = train(seed,method in ('centered','filtered'),method in ('filter_only','filtered'))
                if method=='filtered' and seed==0:
                    WEIGHTS.write_text(json.dumps(weights,indent=2)+'\n')
                for split,events in [('development',stream(seed)),('extra',stream(seed+800,EXTRA,EXTRA_ASK))]:
                    scores = evaluate(weights,events)
                    for case,counts in scores.items():
                        wr.writerow([seed,method,split,case,*counts])
                f.flush()


if __name__=='__main__':
    run()
