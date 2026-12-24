from taijiflow.config import cfg
from pathlib import Path
"""Stress the frozen memory with 64 revisions; evaluate all untouched keys."""
import csv
from tools.retrieval.profiling.flow_probe import HERE, B, K, V, alias_map, build, torch


@torch.inference_mode()
def run():
    torch.set_num_threads(cfg.experiment.threads)
    model = build('memory')
    model.load_state_dict(torch.load(HERE/'memory-demo.pt',weights_only=True,map_location='cpu'))
    model.eval()
    w,r = model.codes()
    aliases = alias_map(0)
    gen = torch.Generator().manual_seed(920000)
    with (Path('overwrite_probe.csv')).open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('keys,method,edits,target_hits,target_total,other_hits,other_total'.split(','))
        for n in (8,32):
            counts = {}
            for _ in range(32):
                ids = torch.rand(B,K,generator=gen).argsort(1)[:,:n]
                keys, queries = w[ids],r[aliases[ids]-K]
                labels = torch.randint(V,(B,n),generator=gen)
                init = keys.transpose(1,2) @ model.value(labels)
                states = dict.fromkeys(('add','delta','exact'),init)
                key = keys[:,0:1]
                for t in range(65):
                    if t:
                        prev = model.value(labels[:,:1])
                        labels[:,:1] = (labels[:,:1]+torch.randint(1,V,(B,1),generator=gen))%V
                        value = model.value(labels[:,:1])
                        predicted = key @ states['delta']
                        for method,old in (('add',0),('delta',predicted),('exact',prev)):
                            states[method] = states[method]+key.transpose(1,2) @ (value-old)
                        torch.testing.assert_close(key @ states['delta'],value,atol=1e-5,rtol=1e-5)
                    if t in (0,1,8,64):
                        for method,state in states.items():
                            hits = model.decode(queries @ state).argmax(-1)==labels
                            acc = counts.setdefault((method,t),[0,0])
                            acc[0] += hits[:,0].sum().item()
                            acc[1] += hits[:,1:].sum().item()
            for (method,t),(edited,unchanged) in counts.items():
                out.writerow([n,method,t,edited,32*B,unchanged,32*B*(n-1)])


if __name__ == '__main__':
    run()
