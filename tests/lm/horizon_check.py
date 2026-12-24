"""Verify independent reset schedules, including the partial last segment."""
import csv
import torch
from taijiflow.lm.memory.addressed import FeedbackStream, correct
from taijiflow.lm.memory.dual_state import signals
from taijiflow.lm.memory.batch import retrieve

torch.set_num_threads(1)
torch.manual_seed(27)
x = torch.randint(12,(9,4096))
for dtype,tol in ((torch.float32,1e-5),(torch.float64,1e-11)):
    z = torch.randn(*x.shape,65,dtype=dtype)
    ids,strong = retrieve(x,'bounded28',32768)
    assert (ids[8,:3] == -1).all() and strong[7].any()
    base = z + 21*signals(x,z)[512]
    expected = correct(correct(base,ids.masked_fill(strong,-1),.5),
                       ids.masked_fill(~strong,-1),1.5)
    for i in range(len(x)):
        if i%8 == 0:
            stream = FeedbackStream(65,9360,21.,.5,compact='bounded28',strong_bonus=1.5)
        else:
            stream.reset_feedback()
        actual = torch.stack([stream.step(logits,c) for logits,c in zip(z[i],x[i])])
        torch.testing.assert_close(actual,expected[i],atol=tol,rtol=tol)

def key(row):
    return row['model'],row['seed'],row['book']

with open('local26_results.csv') as f:
    old = {key(r):r['split'] for r in csv.DictReader(f)}
with open('horizon_results.csv') as f:
    same = {key(r):r['bpc'] for r in csv.DictReader(f) if r['horizon']=='4096'}
assert len(old)==42 and same==old
print('streaming resets and all 42 control scores passed')
