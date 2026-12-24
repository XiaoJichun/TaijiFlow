"""Test the deployed path without any text or training data."""
import torch
from tools.lm.demos.adapt_demo import ensemble
from taijiflow.lm.continual.fast_router import EVIDENCE_CAP, bounded_routes, block_scores, routes, predict_one, load
from taijiflow.lm.continual.continual_lm import T, HERE, BOOKS
from taijiflow.lm.continual.book_router import attach


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.manual_seed(12)
    table,hs = load()
    # One contradictory block can overcome even an arbitrarily strong prior.
    example = torch.tensor([[1000.,0,0,0],[0.,9,0,0],[0.,0,0,0]])
    assert bounded_routes(example,8,False).tolist()==[0,0,1]
    for kind in ('pair','mamba'):
        for mode in ('dual','mixture'):
            models,chars = ensemble(kind,mode)
            h = hs[mode]
            if mode=='mixture':
                for i,expert in enumerate(models[1:],1):
                    assert expert[0].weight is models[0][0].weight
                    assert expert[1].ff[1].base.weight is models[0][1].ff[1].weight
                    separate = attach(kind,HERE/'adapters'/f'{kind}-{BOOKS[i]}-0.pt')
                    for name,value in separate.state_dict().items():
                        assert torch.equal(value,expert.state_dict()[name])
            ids = torch.randint(len(chars),(41*T+7,))
            n = len(ids)//T
            x = ids[:n*T].view(n,T)
            scores = block_scores(table,x)
            # Appending an arbitrary current score cannot change its own decision.
            extended = torch.cat([scores,scores.new_zeros(1,4)])
            for cap in (None,EVIDENCE_CAP[mode]):
                expected = (routes(extended,h,mode=='dual') if cap is None
                            else bounded_routes(extended,cap,mode=='dual'))
                calls = []
                handles = [model.register_forward_hook(lambda m,a,b,i=i:calls.append(i))
                           for i,model in enumerate(models)]
                outputs = list(predict_one(models,ids,table,h,cap))
                for handle in handles:
                    handle.remove()
                assert calls==expected.tolist() and calls[0]==0
                for i,(p,w) in enumerate(outputs):
                    assert w.sum()==1 and w.argmax()==expected[i]
                    ref = models[calls[i]](ids[i*T:(i+1)*T][None])[0]
                    torch.testing.assert_close(p,ref.double().log_softmax(-1))
                changed = ids.clone()
                end = T*4+13
                changed[end:] = (changed[end:]+1)%len(chars)
                before = torch.cat([p for p,w in outputs])
                after = torch.cat([p for p,w in predict_one(models,changed,table,h,cap)])
                assert torch.equal(before[:end],after[:end])
            params = sum(p.numel() for p in torch.nn.ModuleList(models).parameters())
            print(kind,mode,params,'parameters, causal, one model per block, scores matched')


if __name__=='__main__':
    run()
