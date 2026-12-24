"""Check cache payloads, snapshot isolation and streaming equivalence."""
from taijiflow.retrieval.models.address_flow import AddressFlow,CompiledAddress
from tests.retrieval.check import size
from taijiflow.retrieval.models.routing import sample,alias_map,torch,build,K


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    torch.manual_seed(72)
    gen = torch.Generator().manual_seed(700)
    aliases = alias_map(72)
    model = AddressFlow(mode='bounded_vote')
    def reject():
        try:
            CompiledAddress(model)
        except ValueError:
            return
        raise AssertionError('ambiguous addresses accepted')
    reject()
    model.state[:,0] = 1
    reject()
    model.state.zero_()
    for _ in range(16):
        k,v,y,_ = sample(gen,aliases,128,8,'all')
        model.update(k,v,y)
    fast = CompiledAddress(model)
    model.state.zero_()
    assert size(fast.ids)==32
    transformer = build('transformer').eval()
    for n in (8,16,32):
        k,v,y,_ = sample(gen,aliases,128,n,'all')
        bank = cache = None
        for key,value in zip(k[:,:-1].T,v[:,:-1].T):
            _,bank = fast.step(key,value,bank,False)
            _,cache = transformer.step(key,value,cache,False)
        print(n,size(bank)//128,size(cache)//128)
        assert torch.equal(fast.read(k,v),y)
        assert torch.equal(fast.step(k[:,-1],v[:,-1],bank)[0],y)
        result,_ = transformer.step(k[:,-1],v[:,-1],cache)
        torch.testing.assert_close(result,transformer(k,v,last_only=True),atol=2e-5,rtol=1e-5)


if __name__=='__main__':
    check()
