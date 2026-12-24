"""Match true streaming predictions to batched smooth calibration."""
import csv
import torch
from taijiflow.lm.memory import FeedbackStream
from taijiflow.lm.memory.smooth import features,fit,apply_gain
from taijiflow.lm.memory.dual_state import signals
from taijiflow.lm.memory.batch import retrieve

torch.set_num_threads(1)
torch.manual_seed(31)
with open('smooth_results.csv') as f:
    rows = list(csv.DictReader(f))
with open('error_results.csv') as f:
    ref = {(r['model'],r['seed'],r['book']):r['gated'] for r in csv.DictReader(f) if r['mode']=='bounded28'}
assert len(ref)==len(rows)==42
assert all(ref[r['model'],r['seed'],r['book']]==r['gated'] for r in rows)
x = torch.randint(10,(2,4096))
z = torch.randn(*x.shape,65)
ids,strong = retrieve(x,'bounded28',32768)
assert strong.any() and (ids<0).any()
design = features(z,ids,strong)
assert fit(z,x,torch.full_like(ids,-1),design)==[0.]*4
for r in (rows[0],rows[-1]):
    coeff = [float(r[k]) for k in ('weak_offset','weak_slope','strong_offset','strong_slope')]
    slow = float(r['slow'])
    stream = FeedbackStream(65,9360,slow,0.,compact='bounded28',smooth_params=coeff)
    base = z+slow*signals(x,z)[512]
    expected = apply_gain(base,ids,design,coeff)
    for i in range(len(x)):
        stream.reset_feedback()
        actual = torch.stack([stream.step(l,t) for l,t in zip(z[i],x[i])])
        torch.testing.assert_close(actual,expected[i],atol=1e-5,rtol=1e-5)
print('Smooth stream parity, empty hits and 42 baseline scores passed.')
