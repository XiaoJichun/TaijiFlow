"""Evaluate learned replies on held-out names, cities and sentence forms."""
from taijiflow.config import cfg
import csv
from random import Random
import torch
from taijiflow.retrieval.memory.fact_answer import FactMemory,decode,ANSWER
from tools.retrieval.training.fact_answer_train import train,reply
from tools.retrieval.evaluation.fact_eval import PEOPLE,CITIES,ASK,EXTRA_ASK,HELD


def episodes(seed):
    rng = Random(54127+seed)
    mem = FactMemory()
    for name in PEOPLE:
        for r in range(3):
            a,b = rng.sample(CITIES,2)
            def query():
                return rng.choice(ASK[r]+EXTRA_ASK[r]).format(n=name)
            def write(city):
                assert mem.add(rng.choice(HELD[r]).format(n=name,c=city)+'.')
            def deny(city):
                verb = rng.choice((('no longer lives','does not live',"doesn't live"),
                                   ('no longer works','does not work',"doesn't work"),
                                   ('was not born',"wasn't born"))[r])
                return f'{name} {verb} in {city}.'
            def event(key,expected):
                q = query()
                return key,r,q,mem.ask(q),expected
            write(a)
            yield event('initial',a)
            write(b)
            yield event('revision',b)
            mem.add(deny(a))
            yield event('stale_denial',b)
            mem.add(deny(b))
            yield event('withdrawn',None)
            mem.add(deny(b))
            yield event('duplicate',None)
            write(a)
            yield event('restored',a)
            if r:
                q = rng.choice(ASK[0]).format(n=name)
                yield 'other',0,q,mem.ask(q),home
            else:
                home = a


def evaluate():
    torch.set_num_threads(cfg.experiment.threads)
    with open('fact_answer_results.csv','w',newline='') as f:
        wr = csv.writer(f,lineterminator='\n')
        wr.writerow(['seed','copy','case','total','retrieval','value','exact'])
        for seed in range(3):
            events = list(episodes(seed))
            for copy in (True,False):
                model,chars = train(copy,seed)
                if copy and seed==0:
                    torch.save(dict(weights=model.state_dict(),chars=chars,kind='wide_localpair'),ANSWER)
                counts = {}
                for i in range(0,len(events),32):
                    batch = events[i:i+32]
                    out = decode(model,chars,[(q,v) for _,_,q,v,_ in batch],copy)
                    for (case,r,q,got,want),text in zip(batch,out):
                        hit = counts.setdefault(case,[0]*4)
                        hit[0] += 1
                        hit[1] += got==want
                        hit[2] += text.endswith(' '+want+'.') if want else text==reply(r,None)
                        hit[3] += text==reply(r,want)
                for case,hits in counts.items():
                    wr.writerow([seed,int(copy),case,*hits])
                print(seed,copy,counts,flush=True)
                f.flush()


if __name__=='__main__':
    evaluate()
