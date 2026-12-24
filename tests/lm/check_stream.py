"""Compare irregular streaming chunks against full causal forward passes."""
import torch
from taijiflow.lm.models.backbones import build,Attention
from taijiflow.lm.memory.streaming import Stream,fading_scan


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.manual_seed(87)
    x = torch.randint(65,(2,319))
    # Direct recurrence is independent of the triangular solve.
    q,k,v,beta = [torch.randn(2,2,47,d,dtype=torch.float64) for d in (16,16,24,1)]
    k = torch.nn.functional.normalize(k,dim=-1)
    beta = beta.sigmoid()
    state = torch.randn(2,2,16,24,dtype=torch.float64)
    out,last = fading_scan(q,k,v,beta,state,32)
    for i in range(47):
        key = k[:,:,i:i+1]
        state = state*(2**(-1/32))
        err = beta[:,:,i:i+1]*(v[:,:,i:i+1]-key@state)
        state = state+key.transpose(-1,-2)@err
        torch.testing.assert_close(out[:,:,i:i+1],q[:,:,i:i+1]@state)
    torch.testing.assert_close(last,state)
    for kind,opts in [('wide_localpair',dict(half_life=32)),('transformer',dict(window=32))]:
        stream = Stream(build(kind,65),**opts)
        ref = stream(x)
        size = stream.state_bytes()
        stream.reset()
        parts = [stream(z) for z in x.split((1,2,17,127,172),1)]
        torch.testing.assert_close(torch.cat(parts,1),ref,atol=1e-5,rtol=1e-4)
        assert size==stream.state_bytes()
        print(kind,'bounded streaming passed')
    for kind in ('wide_localpair','localdelta','wide','transformer','mamba'):
        model = build(kind,65).eval()
        stream = Stream(model)
        prefix = model(x[:,:48])
        for b in model[1:3]:
            if isinstance(b.mix,Attention):
                freq = b.mix.sn[1].asin()
                angle = torch.outer(torch.arange(x.size(1)),freq)
                b.mix.cs,b.mix.sn = angle.cos(),angle.sin()
        ref = model(x)
        torch.testing.assert_close(prefix,ref[:,:48],atol=1e-5,rtol=1e-4)
        for chunks in ((1,2,17,127,172),(128,128,63)):
            stream.reset()
            assert stream.state_bytes()==0
            parts = [stream(z) for z in x.split(chunks,1)]
            torch.testing.assert_close(torch.cat(parts,1),ref,atol=1e-5,rtol=1e-4)
        stream.reset()
        torch.testing.assert_close(stream(x[:,:48]),prefix,atol=1e-5,rtol=1e-4)
        print(kind,'chunk equivalence and reset passed')


if __name__=='__main__':
    run()
