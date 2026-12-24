"""Check log-space mixing, causality and reproducible restoration of the base."""
import torch
from tools.lm.demos.adapt_demo import ensemble,predict
from taijiflow.lm.continual.continual_lm import route,logp,T


@torch.inference_mode()
def test():
    torch.set_num_threads(1)
    torch.manual_seed(41)
    for kind in ['pair','mamba']:
        for mode in ['dual','mixture']:
            nets,chars = ensemble(kind,mode)
            x = torch.randint(len(chars),(9*T+1,))
            logs = torch.stack([logp(net,x) for net in nets])
            _,expected,_ = route(logs)
            def infer(tokens):
                return torch.cat([out for out,_ in predict(nets,tokens)])
            pred = infer(x[:-1])
            torch.testing.assert_close(pred.exp().sum(1),torch.ones(9*T,dtype=torch.float64))
            observed = pred[torch.arange(9*T),x[1:]].reshape(9,T)
            torch.testing.assert_close(expected,observed,atol=1e-4,rtol=1e-5)
            changed = x[:-1].clone()
            end = 5*T+10
            changed[end:] = (changed[end:]+1)%len(chars)
            torch.testing.assert_close(pred[:end],infer(changed)[:end],rtol=0,atol=0)
            base,_ = ensemble(kind,'base')
            assert torch.equal(logp(base[0],x),logs[0])
            print(kind,mode,'normalized, causal, offline match and base restored')


if __name__=='__main__':
    test()
