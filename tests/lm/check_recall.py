"""Check deployment against an independent suffix counter and tensor scoring."""
from collections import Counter
import torch
from taijiflow.lm.memory.recall_cache import Recall,IndexedRecall,LENGTHS
from tools.lm.evaluation.recall_eval import features,mix
from tools.lm.evaluation.trust_eval import guarded
from tools.lm.reports.trust_report import sequential


def run():
    torch.set_num_threads(1)
    torch.manual_seed(34)
    for limit in (2,37,16384):
        plain,indexed = Recall(limit),IndexedRecall(limit)
        prefix = torch.randint(65,(17000,)).tolist()
        plain.prime(prefix)
        indexed.prime(prefix)
        for x in torch.randint(65,(66000,)).tolist()+[1]*64:
            assert plain.read(x)==indexed.read(x)
    print('Index agrees with direct scan through ring and 16-bit wrap')
    for limit in (2,37,2048):
        data = torch.cat((torch.ones(60,dtype=torch.long),torch.randint(4,(256,)),
                          torch.tensor([0,1,2,3,1,1]*28)))
        p = torch.randn(len(data)-1,4,dtype=torch.float64).softmax(1)
        cache = Recall(limit)
        expected = mix(p.gather(1,data[1:,None]).flatten(),features(data,limit),
                       torch.tensor(cache.params,dtype=p.dtype))
        safe = IndexedRecall(limit)
        reference = Recall(limit)
        bounded = guarded(p.gather(1,data[1:,None]).flatten(),features(data,limit),
                          torch.tensor(cache.params,dtype=p.dtype))
        tokens = data.tolist()
        counts = Recall(limit)
        for i,x in enumerate(tokens[:-1]):
            pred = cache.predict(x,p[i])
            torch.testing.assert_close(pred,sequential(reference,x,p[i]),rtol=1e-12,atol=1e-14)
            q = safe.predict(x,p[i],guard=True)
            assert (q>=.5*p[i]).all()
            torch.testing.assert_close(q.sum(),q.new_tensor(1.))
            torch.testing.assert_close(q[tokens[i+1]],bounded[i])
            torch.testing.assert_close(pred.sum(),pred.new_tensor(1.))
            assert pred.min()>0
            torch.testing.assert_close(pred[tokens[i+1]],expected[i])
            for n,got in zip(LENGTHS,counts.read(x)):
                ref = Counter(tokens[j] for j in range(max(n,i+1-limit),i+1)
                              if tokens[j-n:j]==tokens[i+1-n:i+1])
                assert got==ref
            assert len(cache.history)<=cache.capacity
        print(limit,'bounded history, counts and probabilities passed')


if __name__=='__main__':
    run()
