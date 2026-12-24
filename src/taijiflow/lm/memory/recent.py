"""Exact suffix counts with a moving history window."""
from taijiflow.config import cfg
from collections import Counter, deque

LIMIT = cfg.memory.recent_limit


class Recent:
    """One model-independent online overlay. Query before observing the answer."""
    def __init__(self,length,limit=LIMIT):
        self.prefix = deque(maxlen=length)
        self.history = deque()
        self.counts = {}
        self.limit = limit

    def read(self,token):
        self.prefix.append(token)
        return self.counts.get(tuple(self.prefix),{})

    def observe(self,target):
        key = tuple(self.prefix)
        if len(key) < self.prefix.maxlen:
            return
        if len(self.history)==self.limit:
            old,value = self.history.popleft()
            c = self.counts[old]
            c[value] -= 1
            if not c[value]:
                del c[value]
            if not c:
                del self.counts[old]
        self.history.append((key,target))
        self.counts.setdefault(key,Counter())[target] += 1
