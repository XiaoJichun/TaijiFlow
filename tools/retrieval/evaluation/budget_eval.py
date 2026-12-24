"""Replay identical noisy demonstrations with stable and changing alias meanings."""
import csv
from tools.retrieval.evaluation.detail_csv import detail_csv
from random import Random
from collections import Counter,defaultdict
from tools.retrieval.evaluation.dynamic_eval import LABELS,ALIASES,CITIES,ask,write
from taijiflow.retrieval.memory.noisy_memory import NoisyMemory

CITIES4 = CITIES[:4]
PEOPLE = ['Person'+chr(97+i//26)+chr(97+i%26) for i in range(64)]
POLICIES = ('fifo','balanced','adaptive')


def generate(seed):
    rng = Random(69100+seed)
    facts = {(name,label):rng.choice(CITIES4) for name in PEOPLE for label in LABELS}
    streams = []
    for epoch in range(32):
        # Eight common aliases get three demonstrations per epoch, the rest one.
        turns = list(range(16))+list(range(8))*2
        rng.shuffle(turns)
        for i in turns:
            name = rng.choice(PEOPLE)
            shift = epoch>=16 and i%2==0
            index = i+int(shift)
            value = facts[name,LABELS[index]]
            if rng.random()<.1:
                value = rng.choice([c for c in CITIES4 if c!=value])
            streams.append((epoch,i,name,value))
    return facts,streams


def replay(facts,stream,limit,policy):
    m = NoisyMemory(CITIES4,feedback_bytes=limit,policy=policy)
    for (name,label),city in facts.items():
        assert m.add(write(name,label,city))
    peak = 0
    for t,(epoch,i,name,value) in enumerate(stream,1):
        m.teach(ask(name,ALIASES[i]),value)
        peak = max(peak,m.used_bytes)
        assert limit is None or peak<=limit
        if t%32:
            continue
        for j,alias in enumerate(ALIASES):
            changed = j%2==0 and epoch>=16
            truth = LABELS[j+int(changed)]
            answer = m.route(ask('Mira',alias),True)[1]
            group = 'warmup' if epoch<16 else 'changed' if changed else 'stable'
            result = 'abstain' if answer is None else 'correct' if answer==truth else 'wrong'
            yield epoch+1,group,'common' if j<8 else 'rare',result,peak


def run():
    totals = defaultdict(Counter)
    with detail_csv('budget_runs.csv','w') as f:
        wr = csv.writer(f,lineterminator='\n')
        wr.writerow('seed,limit,policy,epoch,group,frequency,correct,wrong,abstain,peak'.split(','))
        for seed in range(100,120):
            data = generate(seed)
            configs = [(None,'balanced')]+[(17*16*n,p) for n in (4,8,16) for p in POLICIES]
            for limit,policy in configs:
                name = policy if limit else 'unlimited'
                rows = defaultdict(Counter)
                for epoch,group,freq,result,peak in replay(*data,limit,policy):
                    row = rows[epoch,group,freq]
                    row[result] += 1
                    row['peak'] = peak
                    stage = 'before' if epoch==16 else 'after4' if epoch==20 else 'after16' if epoch==32 else None
                    if stage:
                        totals[limit,name,stage,group][result] += 1
                for key,row in rows.items():
                    wr.writerow([seed,limit,name,*key,*[row[k] for k in ('correct','wrong','abstain','peak')]])
    with open('budget_summary.csv','w',newline='') as f:
        wr = csv.writer(f,lineterminator='\n')
        wr.writerow('limit,policy,stage,group,correct,wrong,abstain'.split(','))
        for key,row in totals.items():
            wr.writerow([*key,*[row[k] for k in ('correct','wrong','abstain')]])


if __name__=='__main__':
    run()
