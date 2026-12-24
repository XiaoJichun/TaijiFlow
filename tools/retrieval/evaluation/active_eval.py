"""Evaluate active review with a fixed feedback budget on synthetic streams."""
import csv
from tools.retrieval.evaluation.detail_csv import detail_csv
from collections import Counter,defaultdict
from random import Random
from time import perf_counter
from statistics import median
from tools.retrieval.evaluation.budget_eval import generate,PEOPLE,CITIES4
from tools.retrieval.evaluation.dynamic_eval import LABELS,ALIASES,ask,write
from taijiflow.retrieval.memory.noisy_memory import NoisyMemory
from taijiflow.retrieval.memory.active_budget import requests

METHODS = ('frequency','uniform','uncertain','active')
LIMIT = 4352


def replay(seed,method,scenario):
    facts,stream = generate(seed)
    m = NoisyMemory(CITIES4,feedback_bytes=LIMIT,policy='adaptive')
    for (name,label),city in facts.items():
        m.add(write(name,label,city))
    rng = Random(seed+83300)
    noise = Random(seed+99200)
    shifts = Random(seed+93910)
    # Schedule is private to the answer oracle and scorer.
    switches = {i:16 for i in range(0,16,2)}
    if scenario=='staggered':
        switches = {i:shifts.randrange(10,23) for i in shifts.sample(range(16),8)}
    if scenario=='stationary':
        switches = {}
    order = list(ALIASES)
    people = PEOPLE.copy()
    for epoch in range(32):
        rng.shuffle(order)
        rng.shuffle(people)
        seen = Counter()
        truth = {a:LABELS[(i+int(epoch>=switches.get(i,99)))%len(LABELS)]
                 for i,a in enumerate(ALIASES)}
        def fixed():
            for j in range(32):
                alias = ALIASES[stream[epoch*32+j][1]] if method=='frequency' else order[j%16]
                yield alias,people[j],ask(people[j],alias)
        start = perf_counter()
        batch = (fixed() if method in ('frequency','uniform') else
                 requests(m,order,people,32,select_person=method in ('active','verify','focus','burst'),
                          verify=method in ('verify','focus'),focus=method=='focus',adaptive=method=='burst'))
        for alias,name,q in batch:
            seen[alias] += 1
            correct = facts[name,truth[alias]]
            # Identical error positions and offsets for each method.
            value = CITIES4[(CITIES4.index(correct)+noise.randrange(1,4))%4] if noise.random()<.1 else correct
            m.teach(q,value)
            assert m.used_bytes<=LIMIT
        elapsed = 1000*(perf_counter()-start)
        assert sum(seen.values())==32
        for i,alias in enumerate(ALIASES):
            age = epoch-switches[i]+1 if i in switches else None
            predicted = m.route(ask('Mira',alias),True)[1]
            outcome = 'abstain' if predicted is None else 'correct' if predicted==truth[alias] else 'wrong'
            yield epoch+1,age,outcome,seen[alias],elapsed


def run():
    totals = defaultdict(Counter)
    with detail_csv('active_runs.csv','w') as f:
        wr = csv.writer(f,lineterminator='\n')
        wr.writerow('scenario,seed,method,group,step,correct,wrong,abstain,feedback'.split(','))
        for scenario in ('simultaneous','staggered','stationary'):
            times = defaultdict(list)
            for seed in range(200,220):
                for method in METHODS:
                    rows = defaultdict(Counter)
                    for epoch,age,result,n,elapsed in replay(seed,method,scenario):
                        times[method].append(elapsed)
                        if age is not None and age<1:
                            continue
                        key = ('stable',epoch) if age is None else ('changed',age)
                        rows[key][result] += 1
                        rows[key]['feedback'] += n
                    for key,row in rows.items():
                        totals[(scenario,method,*key)].update(row)
                        wr.writerow([scenario,seed,method,*key,*[row[k] for k in ('correct','wrong','abstain','feedback')]])
                f.flush()
            print(scenario,{k:round(median(v),3) for k,v in times.items()},flush=True)
    with open('active_summary.csv','w',newline='') as f:
        wr = csv.writer(f,lineterminator='\n')
        wr.writerow('scenario,method,group,step,correct,wrong,abstain,feedback'.split(','))
        for key,row in totals.items():
            wr.writerow([*key,*[row[k] for k in ('correct','wrong','abstain','feedback')]])


if __name__=='__main__':
    run()
