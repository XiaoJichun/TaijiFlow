"""Test dynamic addresses and active disambiguation on disjoint people."""
import csv
from tools.retrieval.evaluation.detail_csv import detail_csv
from random import Random
from taijiflow.retrieval.memory.dynamic_memory import DynamicMemory
from taijiflow.retrieval.memory.edit_memory import EditMemory

LABELS = ('studio','workshop','lab','school','clinic','store','farm','warehouse',
          'gallery','bakery','summer camp','winter camp','training base','music school',
          'research lab','design studio')
ALIASES = ('atelier','makerspace','laboratory','academy','practice','shop','ranch','depot',
           'exhibition hall','bakeshop','summer retreat','winter retreat','training center',
           'conservatory','science center','design space')
TEACHERS = 'Alice Bob Eva David Henry Sarah John Leo Sam Jane Rose Mary James Tom Jacob Lucy'.split()
TEST = 'Mira Soren Rika Zeno Nina Iris Noam Omar Luis Hugo Luke Rosa'.split()
CITIES = 'Paris Tokyo Bern Oslo Dublin Cairo Berlin Madrid London York Prague Lima Milan Vienna Rome Boston'.split()
OLD = (('lives in','Where does {} live?'),('works in','Where does {} work?'),
       ('was born in','Where was {} born?'))


def ask(name,label):
    return f'Where is the {label} of {name}?'


def write(name,label,city):
    return f"{name}'s {label} is in {city}."


def profile(seed,count,city_count):
    rng = Random(12200+seed)
    mem = DynamicMemory()
    oracle = {}
    for name in TEACHERS+TEST:
        for label in LABELS[:count]:
            city = rng.choice(CITIES[:city_count])
            assert mem.add(write(name,label,city))
            oracle[name,label] = city
    return mem,oracle


def feedback(seed,count,city_count):
    mem,oracle = profile(seed,count,city_count)
    for method in ('random','balanced','last'):
        for budget in range(1,5):
            mem.candidates.clear()
            row = [0,0,0,0]
            for i,(label,alias) in enumerate(zip(LABELS[:count],ALIASES)):
                people = TEACHERS.copy()
                Random(65200+seed*100+i).shuffle(people)
                for step in range(budget):
                    if len(mem.pool(alias))==1:
                        break
                    last = method=='last' and step==budget-1
                    name = people[0] if method=='random' else mem.suggest(alias,people,last=last)
                    if not name:
                        break
                    people.remove(name)
                    mem.teach(f"Where is {name}'s {alias}?",oracle[name,label])
                    row[0] += 1
                row[1] += len(mem.pool(alias))==1
                for person in TEST:
                    result = mem.ask(ask(person,alias))
                    row[2] += result==oracle[person,label]
                    row[3] += result is not None and result!=oracle[person,label]
            yield [seed,count,city_count,method,budget,*row,count*len(TEST)]


def updates(seed):
    for cls in (EditMemory,DynamicMemory):
        rng = Random(85300+seed)
        m = cls()
        original = {}
        for person in TEST:
            for verb,question in OLD:
                city = rng.choice(CITIES)
                assert m.add(f'{person} {verb} {city}.')
                original[question.format(person)] = city
        cases = {}
        def check(case,question,expected):
            score = cases.setdefault(case,[0,0])
            score[0] += m.ask(question)==expected
            score[1] += 1
        for label in LABELS:
            for person in TEST:
                a,b = rng.sample(CITIES,2)
                q = ask(person,label)
                m.add(write(person,label,a))
                check('first',q,a)
                m.add(f'The {label} of {person} is in {b}.')
                check('revised',q,b)
                m.add(f"It is rumored that {person}'s {label} is in {a}.")
                check('rumor',q,b)
                m.add(f"{person}'s {label} is not in {a}.")
                check('stale',q,b)
                m.add(f"{person}'s {label} is not in {b}.")
                check('withdrawn',q,None)
                m.add(write(person,label,b))
                check('restored',q,b)
            for q,v in original.items():
                check('old',q,v)
        for case,stats in cases.items():
            yield [seed,cls.__name__,case,*stats]


def run():
    assert set(TEACHERS).isdisjoint(TEST)
    with detail_csv('dynamic_alias.csv','w') as f,open('dynamic_updates.csv','w',newline='') as g:
        out = csv.writer(f,lineterminator='\n')
        update = csv.writer(g,lineterminator='\n')
        out.writerow(['seed','labels','cities','method','budget','feedback','resolved','correct','wrong','queries'])
        update.writerow(['seed','model','case','correct','queries'])
        for seed in range(20):
            update.writerows(updates(seed))
            for n in (4,8,16):
                for k in (2,4,8):
                    out.writerows(feedback(seed,n,k))


if __name__=='__main__':
    run()
