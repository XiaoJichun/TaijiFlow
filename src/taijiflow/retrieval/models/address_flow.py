"""Online address inference from answers alone, for separated key/value records."""
from taijiflow.config import cfg
import math
import torch
from taijiflow.retrieval.models.routing import K,V


class AddressFlow:
    def __init__(self,error=cfg.retrieval.error_rate,mode='flow'):
        if mode not in ('vote','flow','bayes','bounded','bounded_vote') or not 0<error<1-1/V:
            raise ValueError('invalid mode or noise rate')
        self.mode,self.error = mode,error
        self.state = torch.zeros(K,K,dtype=torch.float64)
        if mode=='bayes':
            self.state.fill_(1/K)

    def update(self,k,v,y,*,retention=1.):
        if not 0<retention<=1:
            raise ValueError('invalid retention')
        # A missing candidate is neutral. A wrong value is evidence against it.
        same = v[:,:-1]==y[:,None]
        rate = torch.where(same, V*(1-self.error), V*self.error/(V-1)).double()
        delta = torch.zeros(len(y),K,dtype=self.state.dtype)
        delta.scatter_(1,k[:,:-1],same.double() if self.mode.endswith('vote') else rate.log())
        change = torch.zeros_like(self.state).index_add_(0,k[:,-1]-K,delta)
        if self.mode=='bayes':
            self.state.pow_(retention)
            self.state *= (change-change.amax(1,keepdim=True)).exp()
            self.state /= self.state.sum(1,keepdim=True)
        else:
            self.state.mul_(retention).add_(change)
            if self.mode.startswith('bounded'):
                # Limit old odds to one full set of competing addresses.
                limit = math.log(K)
                if self.mode=='bounded_vote':
                    limit /= math.log(V*(1-self.error))
                self.state.sub_(self.state.amax(1,keepdim=True)).clamp_(min=-limit)

    def read(self,k,v):
        scores = self.state[k[:,-1]-K].gather(1,k[:,:-1])
        return v.gather(1,scores.argmax(1,keepdim=True)).flatten()


class CompiledAddress:
    """Frozen snapshot for unique keys and a guaranteed present query."""
    def __init__(self,model):
        winners = model.state.argmax(1)
        if (model.state==model.state.amax(1,keepdim=True)).sum(1).ne(1).any() or winners.unique().numel()!=K:
            raise ValueError('need an unambiguous bijection')
        self.ids = winners.to(torch.uint8)

    def read(self,k,v):
        key = self.ids[k[:,-1]-K,None]
        hit = k[:,:-1]==key
        pos = hit.byte().argmax(1,keepdim=True)
        return v.gather(1,pos).flatten()

    def step(self,k,v,cache=None,read=True):
        if cache is None:
            cache = torch.full((len(k),K),V,dtype=torch.uint8)
        if read:
            value = cache.gather(1,self.ids[k-K].long()[:,None]).flatten()
            if value.eq(V).any():
                raise ValueError('missing key')
            return value.long(),cache
        cache.scatter_(1,k[:,None],v.byte()[:,None])
        return None,cache
