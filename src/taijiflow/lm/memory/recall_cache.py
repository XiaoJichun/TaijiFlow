"""Learn how strongly to trust observed next characters at each suffix length."""
from taijiflow.config import cfg
from taijiflow.assets import LM as ASSETS
import json
import math
from pathlib import Path
from taijiflow.lm.memory.context import SharedHistory

LENGTHS = cfg.memory.recall_lengths
LIMIT = cfg.memory.recall_limit
PATH = (ASSETS / 'recall_weights.json')


class Recall(SharedHistory):
    def __init__(self,limit=LIMIT,weights=None):
        super().__init__(orders=LENGTHS,limit=limit)
        self.params = json.loads(PATH.read_text()) if weights is None else weights
        if len(self.params)!=len(LENGTHS):
            raise ValueError('expected one gate per suffix length')

    def prime(self,tokens):
        self.history[:] = bytes(tokens[-self.capacity:])

    def predict(self,token,p,*,guard=False):
        # Compute the final coefficient of each observation in reverse order.
        # Only traverse the whole vocabulary once, after all suffix matches.
        counts_by_length = self.read(token)
        if not counts_by_length[0]:
            return p
        keep = 1.
        terms = []
        for i in range(len(LENGTHS)-1,-1,-1):
            counts = counts_by_length[i]
            if not counts:
                continue
            bias,freq,confidence = self.params[i]
            n = sum(counts.values())
            logit = bias+freq*math.log(n)+confidence*(max(counts.values())/n-1)
            weight = 1/(1+math.exp(-logit))
            terms.append((counts,keep*weight/n))
            keep *= 1-weight
        scale = 1.
        if guard and keep<.5:
            scale = .5/(1-keep)
            keep = .5
        result = [x*keep for x in p.tolist()]
        for counts,coeff in terms:
            for i,count in counts.items():
                result[i] += scale*coeff*count
        return p.new_tensor(result)


class IndexedRecall(Recall):
    """Link previous matching triples with bounded relative offsets."""
    def __init__(self,limit=LIMIT,weights=None):
        from array import array
        super().__init__(limit,weights)
        if limit>LIMIT:
            raise ValueError('index limit exceeded')
        self.head = array('H',[0])*8192
        self.link = array('H',[0])*limit
        self.position = 0

    def prime(self,tokens):
        self.__init__(self.limit,self.params)
        for token in tokens[-self.capacity:]:
            self.read(token)

    def read(self,token):
        buf = self.history
        buf.append(token)
        if len(buf)>self.capacity:
            del buf[:-self.capacity]
        counts = [{} for _ in LENGTHS]
        self.position += 1
        if len(buf)<3:
            return counts
        key = (buf[-3]*131*131+buf[-2]*131+token)&8191
        # A stale 16-bit head may wrap. Verify the full suffix before counting.
        age = (self.position-self.head[key])&65535
        self.head[key] = self.position&65535
        prev = age if 0<age<=min(self.limit,len(buf)-3) else 0
        while 0<age<=min(self.limit,len(buf)-3):
            end = len(buf)-age
            if buf[end-3:end]==buf[-3:]:
                value = buf[end]
                c = counts[0]
                c[value] = c.get(value,0)+1
                for j in range(1,len(LENGTHS)):
                    n = LENGTHS[j]
                    if end<n or buf[end-n:end]!=buf[-n:]:
                        break
                    c = counts[j]
                    c[value] = c.get(value,0)+1
            step = self.link[(self.position-age)%self.limit]
            if not step:
                break
            age += step
        self.link[self.position%self.limit] = prev
        return counts
