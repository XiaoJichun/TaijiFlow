"""Compare legacy and packed evidence, with the same facts and feedback."""
import csv
import gzip
import math
from pathlib import Path
from random import Random
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from tools.retrieval.evaluation.dynamic_eval import CITIES,ask,write
from taijiflow.retrieval.memory.noisy_memory import NoisyMemory


def size(obj,seen):
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    total = sys.getsizeof(obj)
    if isinstance(obj,dict):
        total += sum(size(k,seen)+size(v,seen) for k,v in obj.items())
    elif isinstance(obj,(list,tuple,set)):
        total += sum(size(v,seen) for v in obj)
    return total


def reference(m,alias,rows):
    """Original algorithm, recomputing contributions in sorted name order."""
    m.pool(alias)
    k = len(m.cities)
    same = math.log(k*(1-m.error))
    other = math.log(k*m.error/(k-1))
    scores = {r:0. for r in sorted(m.labels)}
    u = m.unknown_prior
    scores[None] = math.log(len(scores)*u/(1-u)) if scores and u is not None else 0.
    for _,(answer,values) in sorted(rows.items()):
        for r,city in values.items():
            scores[r] += same if city==answer else other
    peak = max(scores.values())
    weights = {r:math.exp(s-peak) for r,s in scores.items()}
    total = sum(weights.values())
    return {r:w/total for r,w in weights.items()}


def word(i):
    return chr(97+i//26)+chr(97+i%26)


def profile(n,people,density):
    rng = Random(7190+n+people)
    m = NoisyMemory(CITIES[:4])
    alias = 'atelier'
    labels = ['field '+word(i) for i in range(n)]
    for label in labels:
        assert m.add(write('Adam',label,'Paris'))
    old = {}
    for i in range(people):
        name = 'Person'+word(i)
        for j,label in enumerate(labels):
            if j==i%n or rng.random()<density:
                assert m.add(write(name,label,rng.choice(m.cities)))
        answer = rng.choice(m.cities)
        old[name] = (answer,m.snapshot(name))
        m.teach(ask(name,alias),answer)
    assert m.evidence=={alias:old}
    def rescan():
        return reference(m,alias,old)
    def incremental():
        return m.posterior(alias)
    for key,value in rescan().items():
        assert math.isclose(value,incremental()[key],abs_tol=1e-12)
    # Exclude data already owned by facts, label and city tables.
    shared = set()
    size((m.labels,m.cities,m.data),shared)
    legacy = size({alias:old},shared.copy())
    packed = size((m._records,m._counts,m._columns,m._codes),shared.copy())
    with TemporaryDirectory() as d:
        files = []
        for flag in (True,False):
            path = Path(d)/'state.json'
            m.save(path,legacy=flag)
            raw = path.read_bytes()
            files.append(len(raw))
            assert NoisyMemory.load(path).evidence==m.evidence
            if flag:
                compressed = len(gzip.compress(raw,mtime=0))
            else:
                compressed_new = len(gzip.compress(raw,mtime=0))
    timings = {rescan:[],incremental:[]}
    for run in range(9):
        for fn in ((rescan,incremental) if run%2 else (incremental,rescan)):
            start = perf_counter()
            for _ in range(100):
                fn()
            timings[fn].append((perf_counter()-start)*1e4)
    return [n,people,density,legacy,packed,*files,compressed,compressed_new,
            *[round(median(t),3) for t in timings.values()]]


if __name__=='__main__':
    with open('packed_results.csv','w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(('labels,feedback,density,old_evidence_B,new_evidence_B,old_file_B,'
                      'new_file_B,old_gzip_B,new_gzip_B,old_us,new_us').split(','))
        for args in [(16,4,1),(16,16,1),(16,128,1),(64,128,1),(64,128,.5),(64,128,.05)]:
            row = profile(*args)
            print(row,flush=True)
            out.writerow(row)
