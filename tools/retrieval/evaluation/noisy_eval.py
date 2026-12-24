"""Paired relation identification, including sparse and corrupted demonstrations."""
import csv
from tools.retrieval.evaluation.detail_csv import detail_csv
from random import Random
from collections import Counter,defaultdict
from tools.retrieval.evaluation.dynamic_eval import LABELS,ALIASES,TEACHERS,TEST,CITIES,ask,write
from taijiflow.retrieval.memory.dynamic_memory import DynamicMemory
from taijiflow.retrieval.memory.noisy_memory import NoisyMemory

CITIES4 = CITIES[:4]
BUDGETS = (3,6,10,16)
SCENARIOS = ('clean','noise10','sparse','both','first_wrong','unknown')


def simulate(seed,case):
    rng = Random(61800+seed)
    facts = {(n,r):rng.choice(CITIES4) for n in TEACHERS+TEST for r in LABELS}
    missing = .5 if case in ('both','sparse','unknown') else 0
    errors = .1 if case in ('noise10','both') else 0
    records = [write(n,r,c) for (n,r),c in facts.items() if n in TEST or rng.random()>=missing]
    feedback = {}
    for n in TEACHERS:
        for r in LABELS:
            city = facts[n,r]
            wrong = rng.choice([c for c in CITIES4 if c!=city])
            observed = wrong if rng.random()<errors else city
            if case=='unknown':
                observed = rng.choice(CITIES4)
            feedback[n,r] = observed,wrong

    for method in ('strict','random','active','cautious'):
        m = DynamicMemory() if method=='strict' else NoisyMemory(CITIES4,unknown_prior=.5 if method=='cautious' else None)
        for text in records:
            m.add(text)
        for i,(label,alias) in enumerate(zip(LABELS,ALIASES)):
            people = TEACHERS.copy()
            Random(31200+seed*100+i).shuffle(people)
            used = 0
            for budget in BUDGETS:
                while used<budget and people:
                    if method=='strict' and len(m.pool(alias))==1:
                        break
                    name = people[0] if method=='random' else m.suggest(alias,people)
                    if name is None:
                        break
                    people.remove(name)
                    observed,wrong = feedback[name,label]
                    if case=='first_wrong' and used==0:
                        observed = wrong
                    if method=='random' and not m.snapshot(name):
                        continue
                    try:
                        m.teach(ask(name,alias),observed)
                    except ValueError:
                        if method!='strict':
                            raise
                    used += 1
                pred = m.route(ask(TEST[0],alias),True)[1]
                correct = pred==label and case!='unknown'
                wrong = pred is not None and not correct
                yield method,budget,used,int(correct),int(wrong),int(pred is None)


def run():
    totals = defaultdict(Counter)
    keys = ['feedback','correct','wrong','abstain']
    with detail_csv('noisy_runs.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['scenario','seed','method','budget',*keys])
        for case in SCENARIOS:
            for seed in range(100,120):
                group = defaultdict(Counter)
                for method,budget,*row in simulate(seed,case):
                    group[method,budget].update(dict(zip(keys,row)))
                for (method,budget),stats in group.items():
                    totals[case,method,budget].update(stats)
                    out.writerow([case,seed,method,budget,*[stats[k] for k in keys]])
    with open('noisy_summary.csv','w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['scenario','method','budget','mean_feedback','correct','wrong','abstain'])
        for key,s in totals.items():
            assert s['correct']+s['wrong']+s['abstain']==320
            row = [*key,round(s['feedback']/320,4),s['correct'],s['wrong'],s['abstain']]
            out.writerow(row)
            if key[2] in (6,16):
                print(row,flush=True)


if __name__=='__main__':
    run()
