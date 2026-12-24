"""Verify calibrated retrieval against streaming, baselines and revisions."""
import csv
from pathlib import Path
import sys
import torch
from taijiflow.lm.memory.addressed import FeedbackStream,correct
from taijiflow.lm.memory.compact_address import memory_for
from taijiflow.lm.memory.batch import observe, groups, retrieve
from taijiflow.lm.models.checkpoints import load
from taijiflow.lm.data import corpus
from taijiflow.lm.experiments.metrics import batch
from taijiflow.lm.memory.dual_state import signals

torch.set_num_threads(1)
with open('error_results.csv') as f:
    rows = list(csv.DictReader(f))
key = lambda r: (r['model'],r['seed'],r['book'],r['mode'])
with open('tier29_results.csv') as f:
    reference = {key(r):r['bpc'] for r in csv.DictReader(f)}
assert len(reference)==126
assert reference == {key(r):r['split'] for r in rows if r['mode']!='error29'}

# Force the candidate, promotion, re-confirmation, revision and expiry paths.
for surprising in (False,True):
    m = memory_for('error29')
    keys = [q*m.width+(-1597*q)%m.width for q in range(25)]
    m.step(0)
    m.step(0)
    m.step(0)
    m.observe(17,surprising)
    for q in range(1,3):
        m.put(keys[q],7)
    assert m.get(0)==(17 if surprising else -1)
    assert not m.confirmed(m.get(0))
    m.put(0,17)
    assert m.confirmed(m.get(0))==surprising
    m.put(0,18)
    assert m.get(0)==18 and not m.confirmed(18)
    for k in keys[3:]:
        m.put(k,4)
        assert m.get(0) in (18,-1)
    assert m.get(0)==-1

chars,_,_,test = corpus(Path(sys.argv[1]))
for kind in ('wide','transformer'):
    net = load(Path(sys.argv[2]),kind,chars,0)
    x,y,z = batch(net,test[:8193],4096)
    for mode in ('bounded28','error29'):
        r = next(v for v in rows if key(v)==(kind,'0','shakespeare',mode))
        slow = float(r['slow'])
        a,b,c,d = [float(r[k]) for k in ('weak_high','weak_low','strong_high','strong_low')]
        ids,flags = observe(x,z) if mode=='error29' else retrieve(x,mode,32768)
        expected = z+slow*signals(x,z)[512]
        for part,g in zip(groups(ids,flags,z),(a,b,c,d)):
            expected = correct(expected,part,g)
        stream = FeedbackStream(65,9360 if mode=='bounded28' else 9038,slow,a,
                                compact=mode,strong_bonus=c,low_bonuses=(b,d))
        for i in range(len(x)):
            stream.reset_feedback()
            actual = torch.stack([stream.step(l,t) for l,t in zip(z[i],x[i])])
            torch.testing.assert_close(actual,expected[i],atol=1e-5,rtol=1e-5)
        print(kind,mode,'passed')
