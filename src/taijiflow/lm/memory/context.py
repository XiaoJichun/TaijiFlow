"""Online suffix interpolation for a frozen character model."""
from taijiflow.config import cfg
from taijiflow.lm.memory.recent import Recent, LIMIT
import torch

ORDERS = cfg.memory.suffix_orders


def interpolate(p, hits, total, strength, weight):
    return p + weight*(hits-total*p)/(total+strength)


class SuffixMemory:
    def __init__(self,orders=ORDERS,limit=LIMIT,strength=cfg.memory.suffix_strength,weight=cfg.memory.suffix_weight):
        self.caches = [Recent(n,limit=limit) for n in orders]
        self.strength,self.weight = strength,weight

    def predict(self,token,p):
        for cache in self.caches:
            counts = cache.read(token)
            if counts:
                keys,values = zip(*counts.items())
                hits = torch.zeros_like(p)
                hits[list(keys)] = p.new_tensor(values)
                p = interpolate(p,hits,sum(values),self.strength,self.weight)
        return p

    def observe(self,target):
        for cache in self.caches:
            cache.observe(target)


class SharedHistory:
    """One byte per observed symbol. Scan only past matches with known successors."""
    def __init__(self,orders=ORDERS,limit=LIMIT,strength=cfg.memory.shared_strength,weight=cfg.memory.shared_weight):
        self.orders = tuple(orders)
        if not self.orders or tuple(sorted(set(self.orders)))!=self.orders or min(self.orders)<1 or limit<1 or strength<=0 or not 0<=weight<=1:
            raise ValueError('invalid history configuration')
        self.limit,self.strength,self.weight = limit,strength,weight
        self.capacity = limit+max(self.orders)
        self.history = bytearray()

    def read(self,token):
        buf = self.history
        buf.append(token)
        if len(buf)>self.capacity:
            del buf[:-self.capacity]
        result = [{} for _ in self.orders]
        n = self.orders[0]
        if len(buf)<=n:
            return result
        # Each longer match ends at the same offset as a shortest match.
        suffixes = [buf[-m:] for m in self.orders]
        start = max(0,len(buf)-self.limit-n)
        while (i := buf.find(suffixes[0],start,-1)) >= 0:
            end = i+n
            value = buf[end]
            result[0][value] = result[0].get(value,0)+1
            for j in range(1,len(self.orders)):
                m = self.orders[j]
                if end<m or not buf.startswith(suffixes[j],end-m):
                    break
                counts = result[j]
                counts[value] = counts.get(value,0)+1
            start = i+1
        return result

    def predict(self,token,p):
        for counts in self.read(token):
            if counts:
                freq = torch.zeros_like(p)
                for i,v in counts.items():
                    freq[i] = v
                p = interpolate(p,freq,sum(counts.values()),self.strength,self.weight)
        return p
