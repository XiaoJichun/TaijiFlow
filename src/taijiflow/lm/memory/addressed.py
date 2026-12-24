"""Direct-mapped trigram successor memory, with full-key collision checks."""
import torch
from taijiflow.lm.memory.smooth import gain as smooth_gain


def slot(key,capacity):
    if capacity<1 or capacity & (capacity-1) or capacity>2**30:
        raise ValueError('expected a power of two from 1 through 2**30')
    return ((key*2654435761)&0xffffffff) >> (32-(capacity.bit_length()-1))


class Successors:
    """One CPU stream. Feed the current token before predicting the next."""
    def __init__(self,vocab,capacity):
        if not 1<vocab<=256:
            raise ValueError('byte vocabulary required')
        slot(0,capacity)
        self.vocab,self.capacity = vocab,capacity
        # Zero denotes empty. Store a 24-bit trigram plus its successor.
        dtype = torch.int32 if vocab**4 < 2**31 else torch.int64
        self.entries = torch.zeros(capacity,dtype=dtype)
        self.key,self.count = 0,0

    def step(self,token):
        token = int(token)
        if not 0<=token<self.vocab:
            raise ValueError('invalid token')
        if self.count==3:
            i = slot(self.key,self.capacity)
            self.entries[i] = self.key*self.vocab+token+1
        self.count = min(3,self.count+1)
        self.key = (self.key*self.vocab+token)%(self.vocab**3)
        i = slot(self.key,self.capacity)
        key,value = divmod(self.entries[i].item()-1,self.vocab)
        if self.count==3 and key==self.key:
            return value
        return -1


def lookup(x,vocab,capacity,tagged=True):
    """Parallel equivalent for full CPU blocks. -1 denotes a miss."""
    out = torch.full_like(x,-1)
    if x.size(1)<4:
        return out
    key = (x[:,:-2]*vocab+x[:,1:-1])*vocab+x[:,2:]
    address = slot(key,capacity)
    # The immediate predecessor in the same slot has a known successor.
    order = address.argsort(dim=1,stable=True)
    previous = order.roll(1,1)
    valid = (previous<order) & (address.gather(1,order)==address.gather(1,previous))
    if tagged:
        valid &= key.gather(1,order)==key.gather(1,previous)
    value = x.gather(1,(previous+3).clamp_max(x.size(1)-1))
    out[:,2:].scatter_(1,order,value.masked_fill(~valid,-1))
    return out


def correct(logits,ids,gain):
    scores = logits.clone()
    scores.scatter_add_(2,ids.clamp_min(0).unsqueeze(-1),((ids>=0).to(logits)*gain).unsqueeze(-1))
    return scores


class FeedbackStream:
    """CPU, one stream. Start a new instance when resetting a document."""
    def __init__(self,vocab,capacity,slow_gain,bonus,*,compact=None,strong_bonus=None,low_bonuses=None,smooth_params=None):
        from taijiflow.lm.memory.dual_state import ScalarFeedback
        from taijiflow.lm.memory.compact_address import CONFIRMABLE, LOW_PROBABILITY, memory_for
        self.reader = ScalarFeedback(slow_gain=slow_gain)
        if compact is None:
            self.memory = Successors(vocab,capacity)
        else:
            self.memory = memory_for(compact)
            expected = self.memory.capacity
            if vocab!=65 or capacity!=expected:
                raise ValueError(f"compact layout requires 65 symbols and {expected} entries")
        if strong_bonus is not None and compact not in CONFIRMABLE:
            raise ValueError('strong_bonus requires a confirmation-capable table')
        if low_bonuses is not None and (strong_bonus is None or len(low_bonuses)!=2):
            raise ValueError('expected weak and strong low-probability bonuses and strong_bonus')
        if smooth_params is not None:
            if compact not in CONFIRMABLE or len(smooth_params)!=4:
                raise ValueError('smooth readout requires four coefficients and a confirmation-capable table')
            if low_bonuses is not None or strong_bonus is not None:
                raise ValueError('choose either smooth or threshold calibration')
        self.smooth_params = smooth_params
        self.low_bonuses = low_bonuses
        self.use_error = compact == 'error29'
        self.threshold = LOW_PROBABILITY
        self.strong_bonus = strong_bonus
        self.bonus = bonus
        self.cache = None

    def reset_feedback(self):
        """Reset prediction errors while preserving successor memory."""
        self.cache = None

    @torch.no_grad()
    def step(self,logits,token):
        if logits.shape!=(self.memory.vocab,):
            raise ValueError('expected one vector of logits')
        token = int(token)
        if not 0 <= token < self.memory.vocab:
            raise ValueError('invalid token')
        if self.use_error:
            rare = self.cache is not None and self.cache[0][0,token].item() < self.threshold
            hit = self.memory.observe(token,rare)
        else:
            hit = self.memory.step(token)
        scores,self.cache = self.reader.step(logits[None],torch.tensor([token]),self.cache)
        if hit >= 0:
            scores[0,hit] += self._read_gain(hit)
        return scores[0]

    def _read_gain(self, hit):
        """Score a matched successor using only the current raw LM probability."""
        if self.smooth_params is not None:
            return smooth_gain(self.cache[0][0,hit].item(),
                               self.memory.confirmed(hit), self.smooth_params)
        strong = self.strong_bonus is not None and self.memory.confirmed(hit)
        if self.low_bonuses is not None and self.cache[0][0,hit].item() < self.threshold:
            return self.low_bonuses[int(strong)]
        return self.strong_bonus if strong else self.bonus
