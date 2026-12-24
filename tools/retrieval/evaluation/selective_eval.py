from taijiflow.config import cfg
from pathlib import Path
"""Learn write decisions from final answers. Stress conflicting events and revisions."""
import csv
from random import Random
import torch
from taijiflow.retrieval.memory.selective_memory import HERE, WIDTH, SelectiveMemory, encode, decode
from taijiflow.retrieval.models.pair_route import aliases
from taijiflow.retrieval.memory.pair_memory import N,V

# Generator ground truth. Training sees only final values, including missing (V).
def valid(source,action):
    return source in (0,2,5,7) and action in (1,2,4,7)


def train(seed):
    rng = torch.Generator().manual_seed(9200+seed)
    # One address per sequence. The frozen pair router separates addresses at inference.
    examples = torch.tensor([(s,a,valid(s,a)) for s in range(8) for a in range(8) if s!=a])
    weights = torch.nn.Parameter(torch.zeros(2,8))
    opt = torch.optim.Adam([weights],lr=.12)
    for _ in range(400):
        s,a,ok = examples[torch.randint(len(examples),(256,8),generator=rng)].unbind(-1)
        values = torch.randint(V,(256,8),generator=rng)
        last = (ok*torch.arange(1,9)).amax(1,keepdim=True)
        values = torch.nn.functional.pad(values,(1,0),value=V)
        target = values.gather(1,last)
        p = (weights[0,s]+weights[1,a]).sigmoid()
        # Probability that each write survives all later writes, including initial missing.
        survive = (1-p).flip(1).cumprod(1).flip(1)
        mass = torch.nn.functional.pad(p,(1,0),value=1)*torch.nn.functional.pad(survive,(0,1),value=1)
        loss = -(mass*(values==target)).sum(1).clamp_min(1e-12).log().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    probabilities = (weights[0,:,None]+weights[1,None,:]).detach().sigmoid().tolist()
    decisions = [[p>.5 for p in row] for row in probabilities]
    return bytes(sum(int(hit)<<a for a,hit in enumerate(row)) for row in decisions),probabilities


KEYS = [(a,b) for a in range(N) for b in range(N) if (a-b)%4==1]
POS = [(i,i) for i in range(8) if valid(i,i)]
NEG = [(i,i) for i in range(8) if not valid(i,i)]


def sample(rng, gap, case):
    key = rng.choice(KEYS)
    old,new = rng.sample(range(V),2)
    first = rng.choice(NEG if case=='missing' else POS)
    second = rng.choice(POS if case=='revision' else NEG)
    lines = [encode(*first,*key,old),encode(*second,*key,new)]
    for _ in range(gap//WIDTH):
        other = rng.choice(KEYS)
        if rng.random()<.125 or other==key:
            source,action = rng.choice(NEG)
            other = key
        else:
            source,action = rng.randrange(8),rng.randrange(8)
        lines.append(encode(source,action,*other,rng.randrange(V)))
    target = {'early':old,'revision':new,'missing':None}[case]
    return ''.join(lines),key,target


def answer(store,query):
    try:
        return store.read(*query)
    except KeyError:
        return None


def repeated_drafts(gates,probs):
    # All held-out negative combinations, repeated identical conflicting values.
    with (Path('selective_burst.csv')).open('w',newline='') as f:
        wr = csv.writer(f,lineterminator='\n')
        wr.writerow(['seed','source','action','count','soft_correct','selective_correct'])
        maps = aliases(0).tolist()
        for seed,gate in enumerate(gates):
            for s,a in NEG:
                store = SelectiveMemory(gate)
                store.feed(encode(2,2,1,0,3))
                p = probs[seed][2][2]
                soft = [p,0.,1-p]
                q = probs[seed][s][a]
                for n in range(1,4097):
                    soft = [(1-q)*x for x in soft]
                    soft[1] += q
                    store.feed(encode(s,a,1,0,7))
                    if n in (16,64,256,512,1024,4096):
                        ok = store.read(maps[0][1],maps[1][0])==3
                        wr.writerow([seed,s,a,n,int(soft[0]==max(soft)),int(ok)])


def evaluate():
    torch.set_num_threads(cfg.experiment.threads)
    maps = aliases(0).tolist()
    gates,probs = zip(*(train(i) for i in range(3)))
    for gate in gates:
        print('decisions',sum(bool(gate[s]&(1<<a))==valid(s,a)
                              for s in range(8) for a in range(8)),'/64',flush=True)
    repeated_drafts(gates,probs)
    (HERE/'write-gate.bin').write_bytes(gates[0])
    with (Path('selective_results.csv')).open('w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['gap','case','queries','selective','blind','recent32','full','soft','mean_payload','max_payload'])
        for gap in (256,1024,4096,8192):
            for case in ('early','revision','missing'):
                hits = [0]*5
                sizes = []
                for seed,gate in enumerate(gates):
                    rng = Random(130000+gap*10+seed)
                    store = SelectiveMemory(gate)
                    for _ in range(128):
                        text,key,target = sample(rng,gap,case)
                        assert len(text)==gap+2*WIDTH
                        query = (maps[0][key[0]],maps[1][key[1]])
                        store.reset()
                        for start in range(0,len(text),127):
                            store.feed(text[start:start+127])
                        sizes.append(store.store.payload)
                        # Exact match and latest accepted record, with the same learned gate.
                        mapped = (store.store.mapping[query[0]],store.store.mapping[N+query[1]])
                        soft = [0.0]*V+[1.0]
                        blind = recent = full = None
                        for i in range(0,len(text),WIDTH):
                            s,a,u,v,value = decode(text[i:i+WIDTH])
                            if (u,v)==mapped:
                                p = probs[seed][s][a]
                                soft = [(1-p)*x for x in soft]
                                soft[value] += p
                                blind = value
                                if gate[s]&(1<<a):
                                    full = value
                                    if i>=len(text)-32*WIDTH:
                                        recent = value
                        predicted = soft.index(max(soft))
                        for j,result in enumerate((answer(store,query),blind,recent,full,
                                                   None if predicted==V else predicted)):
                            hits[j] += result==target
                row = [gap,case,len(sizes),*hits,round(sum(sizes)/len(sizes),2),max(sizes)]
                out.writerow(row)
                print(row,flush=True)


if __name__=='__main__':
    evaluate()
