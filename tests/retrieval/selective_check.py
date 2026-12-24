from pathlib import Path
"""Check interleaved histories, all possible queries and arbitrary stream cuts."""
import csv
from random import Random
from tools.retrieval.evaluation.selective_eval import valid, answer, aliases, SelectiveMemory, encode, HERE, N, V


def run():
    store = SelectiveMemory()
    maps = aliases(0).tolist()
    for src in range(8):
        for act in range(8):
            assert bool(store.gate[src] & (1<<act))==valid(src,act)
    for cut in range(1,16):
        store.reset()
        record = encode(2,2,0,0,0)
        store.feed(record[:cut])
        try:
            store.read(0,0)
        except ValueError:
            pass
        else:
            raise AssertionError('unfinished input')
        store.feed(record[cut:])
        assert store.read(maps[0][0],maps[1][0])==0
    store.reset()
    assert answer(store,(maps[0][0],maps[1][0])) is None
    try:
        store.feed('99 00 00 00 00;\n')
    except ValueError:
        pass
    else:
        raise AssertionError('invalid event accepted')
    with (Path('selective_random.csv')).open('w',newline='') as f:
        wr = csv.writer(f,lineterminator='\n')
        wr.writerow(['seed','characters','revisions','active','missing','age_ge_4096','hits','payload'])
        for seed in range(3):
            rng = Random(240000+seed)
            store.reset()
            oracle = {}
            edits = 0
            last = 0
            for stop in (256,1024,4096,16384):
                batch = []
                for t in range(last,stop):
                    s,a = rng.randrange(8),rng.randrange(8)
                    key = rng.randrange(N),rng.randrange(N)
                    v = rng.randrange(V)
                    batch.append(encode(s,a,*key,v))
                    if valid(s,a):
                        edits += key in oracle and oracle[key][0]!=v
                        oracle[key] = v,t
                text = ''.join(batch)
                pos = 0
                while pos<len(text):
                    end = pos+rng.randint(1,251)
                    store.feed(text[pos:end])
                    pos = end
                hits = old = 0
                for u in range(N):
                    for v in range(N):
                        expected,time = oracle.get((u,v),(None,None))
                        got = answer(store,(maps[0][u],maps[1][v]))
                        assert got==expected
                        hits += 1
                        old += time is not None and (stop-time-1)*16>=4096
                wr.writerow([seed,stop*16,edits,len(oracle),N*N-len(oracle),old,hits,store.store.payload])
                last = stop
    print('All random histories, record boundaries, reset and invalid field checks passed.')


if __name__=='__main__':
    run()
