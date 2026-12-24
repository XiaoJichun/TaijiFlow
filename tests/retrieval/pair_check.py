"""Validate deployment against independent alias labels and a plain dictionary."""
import argparse
import csv
from pathlib import Path
from taijiflow.assets import RETRIEVAL
from random import Random
from statistics import median
from time import perf_counter_ns
from taijiflow.retrieval.memory.pair_memory import PairMemory, N, V
from taijiflow.retrieval.models.pair_route import PairRouter, torch, aliases, groups


def timed(fn):
    times = []
    for _ in range(7):
        start = perf_counter_ns()
        fn()
        times.append((perf_counter_ns()-start)/4096)
    return round(median(times))


def run(folder):
    torch.set_num_threads(1)
    assert not set(groups(True).tolist()).intersection(groups(False).tolist())
    assert len(groups(True))==256 and len(groups(False))==768
    with open('pair_storage.csv','w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['seed','records','payload_B','updated','others','misses','read_ns','dict_ns'])
        for seed in range(3):
            router = PairRouter('ordered')
            router.load_state_dict(torch.load(folder/f'ordered-{seed}.pt',weights_only=True))
            code = bytes(router.compile().flatten().tolist())
            if seed==0:
                (RETRIEVAL / 'pair-demo.bin').write_bytes(code)
            maps = aliases(seed).tolist()
            queries = {(i,j):(maps[0][i],maps[1][j]) for i in range(N) for j in range(N)}
            rng = Random(seed+12345)
            keys = list(queries)
            rng.shuffle(keys)
            store, reference = PairMemory(code), {}
            for invalid in (-1,N,1.0):
                try:
                    store.write(0,invalid,1)
                except ValueError:
                    continue
                raise AssertionError('invalid component accepted')
            for n in (8,32,128,511,512,513,1024):
                for key in keys[len(reference):n]:
                    reference[key] = rng.randrange(V)
                    store.write(*key,reference[key])
                # Check contents before revisions, including sparse-to-dense migration.
                assert all(store.read(*queries[k])==v for k,v in reference.items())
                for key in keys[n:]:
                    try:
                        store.read(*queries[key])
                    except KeyError:
                        continue
                    raise AssertionError('missing record returned a value')
                for t in range(4*n):
                    key = keys[t%(n//2)]
                    reference[key] = (reference[key]+rng.randrange(1,V))%V
                    store.write(*key,reference[key])
                    assert store.read(*queries[key])==reference[key]
                assert store.count==n
                assert all(store.read(*queries[k])==v for k,v in reference.items())
                requests = [queries[keys[rng.randrange(n)]] for _ in range(4096)]
                def plain():
                    for i,j in requests:
                        reference[code[i],code[N+j]]
                def packed():
                    for i,j in requests:
                        store.read(i,j)
                out.writerow([seed,n,store.payload,n//2,n-n//2,N*N-n,timed(packed),timed(plain)])
    print('All seeds passed insert, missing-key, migration, and overwrite checks.')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path,default=Path('pair_runs'))
    run(parser.parse_args().folder)
