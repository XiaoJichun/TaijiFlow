"""Revisable query aliases for a configured, finite set of possible answers."""
from taijiflow.config import cfg
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
import re
from taijiflow.retrieval.memory.dynamic_memory import DynamicMemory,QUESTIONS,PERSON,LABEL,match


def entropy(probs):
    return -sum(p*math.log(p) for p in probs if p>0)


class NoisyMemory(DynamicMemory):
    def __init__(self,cities,*,error=cfg.retrieval.error_rate,threshold=cfg.retrieval.confidence,unknown_prior=None,
                 feedback_bytes=None,policy="balanced"):
        super().__init__()
        self.cities = tuple(cities)
        k = len(self.cities)
        if k<2 or len(set(self.cities))!=k or any(not re.fullmatch(PERSON,c) for c in self.cities):
            raise ValueError('expected distinct city names')
        if not 0<error<1-1/k or not .5<threshold<1:
            raise ValueError('invalid error rate or threshold')
        if unknown_prior is not None and not 0<unknown_prior<1:
            raise ValueError('unknown_prior must be between zero and one')
        self.unknown_prior = unknown_prior
        self.error,self.threshold = error,threshold
        if feedback_bytes is not None and (type(feedback_bytes) is not int or feedback_bytes<=0):
            raise ValueError('feedback_bytes must be a positive integer')
        if policy=='adaptive' and feedback_bytes is None:
            raise ValueError('adaptive policy requires a feedback budget')
        if policy not in ('fifo','balanced','adaptive'):
            raise ValueError('unknown eviction policy')
        self.feedback_bytes = feedback_bytes
        self.policy_name = policy
        self._age = {}
        self._usage = {}
        self.used_bytes = 0
        self._records = {}
        self._counts = {}
        self._columns = []
        self._codes = {city:i+1 for i,city in enumerate(self.cities)}
        self._width = (k.bit_length()+7)//8

    def _pack(self,answer,values):
        # The first field is the answer. Zero means an unobserved relation.
        codes = [self._codes[answer]]
        codes.extend(self._codes.get(values.get(r),0) for r in self._columns)
        while codes[-1]==0:
            codes.pop()
        if self._width==1:
            return bytes(codes)
        return b''.join(x.to_bytes(self._width,'little') for x in codes)

    def _fields(self,record):
        if self._width==1:
            return record
        w = self._width
        return [int.from_bytes(record[i:i+w],'little') for i in range(0,len(record),w)]

    def _unpack(self,record):
        codes = self._fields(record)
        return self.cities[codes[0]-1],{r:self.cities[c-1] for r,c in zip(self._columns,codes[1:]) if c}

    @property
    def evidence(self):
        """Materialize a detached view in the original demonstration format."""
        return {a:{name:self._unpack(rec) for name,rec in rows.items()}
                for a,rows in self._records.items()}

    def _adjust(self,alias,record,delta):
        counts = self._counts.setdefault(alias,{})
        fields = self._fields(record)
        for label,code in zip(self._columns,fields[1:]):
            if code:
                if label not in counts:
                    counts[label] = [0,0]
                counts[label][int(code!=fields[0])] += delta
                if delta<0 and not any(counts[label]):
                    del counts[label]

    def _put(self,alias,name,record):
        rows = self._records.setdefault(alias,{})
        if name in rows:
            self._remove(alias,name)
        if self.feedback_bytes is not None:
            self._age[alias,name] = None
        self.used_bytes += len(record)
        self._usage[alias] = self._usage.get(alias,0)+len(record)
        rows[name] = record
        self._adjust(alias,record,1)

    def _remove(self,alias,name):
        record = self._records[alias].pop(name)
        self._adjust(alias,record,-1)
        self._age.pop((alias,name),None)
        self.used_bytes -= len(record)
        self._usage[alias] -= len(record)
        if not self._usage[alias]:
            del self._usage[alias]

    def _trim(self):
        while self.feedback_bytes is not None and self.used_bytes>self.feedback_bytes:
            if self.policy_name=='fifo':
                alias,name = next(iter(self._age))
            else:
                largest = max(self._usage.values())
                alias,name = next(k for k in self._age if self._usage[k[0]]==largest)
            self.forget(alias,name)

    def pool(self,alias):
        super().pool(alias)
        return frozenset(self.labels)

    def posterior(self,alias):
        """Score registered relations against an unrelated-alias hypothesis."""
        self.pool(alias)  # also validates that the alias is not a registered address
        k = len(self.cities)
        same = math.log(k*(1-self.error))
        other = math.log(k*self.error/(k-1))
        scores = {r:0. for r in sorted(self.labels)}
        u = self.unknown_prior
        scores[None] = math.log(len(scores)*u/(1-u)) if scores and u is not None else 0.
        if self.policy_name=='adaptive':
            return self._adaptive(alias,scores)
        for r,(yes,no) in self._counts.get(alias,{}).items():
            scores[r] = yes*same+no*other
        peak = max(scores.values())
        weights = {r:math.exp(s-peak) for r,s in scores.items()}
        total = sum(weights.values())
        return {r:w/total for r,w in weights.items()}

    def _adaptive(self,alias,scores):
        """Filter the retained observations in time order, allowing a 0.1% reset."""
        k = len(self.cities)
        prior = [1.]*len(self._columns)+[math.exp(scores[None])]
        total = sum(prior)
        prior = [p/total for p in prior]
        probs = prior
        for record in self._records.get(alias,{}).values():
            fields = self._fields(record)
            probs = [(1-cfg.retrieval.prior_mix)*p+cfg.retrieval.prior_mix*q for p,q in zip(probs,prior)]
            for i,code in enumerate(fields[1:]):
                if code:
                    probs[i] *= k*(1-self.error) if code==fields[0] else k*self.error/(k-1)
            norm = sum(probs)
            probs = [p/norm for p in probs]
        return dict(zip([*self._columns,None],probs))

    def _refresh(self,alias):
        post = self.posterior(alias)
        best = max(post,key=post.get)
        self.candidates[alias] = {best} if best is not None and post[best]>=self.threshold else set()

    def add(self,text):
        count = len(self.labels)
        changed = super().add(text)
        if len(self.labels)!=count:
            # Append only: existing snapshots must never change meaning.
            self._columns.append(next(iter(self.labels.difference(self._columns))))
            for alias in self._records:
                self._refresh(alias)
        return changed

    def snapshot(self,name):
        return {r:self.data[name,r] for r in self.labels if self.data.get((name,r)) in self.cities}

    def teach(self,question,answer):
        m = match(question,QUESTIONS)
        if not m or answer not in self.cities:
            raise ValueError('expected a supported question and an in-domain answer')
        name,alias = m['name'],m['label']
        self.pool(alias)
        values = self.snapshot(name)
        if not values:
            raise ValueError('no usable observations for this person')
        record = self._pack(answer,values)
        if self.feedback_bytes is not None and len(record)>self.feedback_bytes:
            raise ValueError('single record exceeds feedback budget')
        self._put(alias,name,record)
        self._trim()
        if alias not in self._records:
            return None
        self._refresh(alias)
        return next(iter(self.candidates[alias]),None)

    def suggest(self,alias,people,*,last=False):
        """Maximize mutual information with the next noisy answer."""
        post = self.posterior(alias)
        k = len(self.cities)
        other = self.error/(k-1)
        noise = entropy([1-self.error]+[other]*(k-1))
        best,score = None,1e-12
        for name in people:
            if name in self._records.get(alias,{}):
                continue
            mass = dict.fromkeys(self.cities,0.)
            for r,v in self.snapshot(name).items():
                mass[v] += post[r]
            known = sum(mass.values())
            common = (1-known)/k+known*other
            predicted = [common+p*(1-self.error-other) for p in mass.values()]
            gain = entropy(predicted)-known*noise-(1-known)*math.log(k)
            if gain>score:
                best,score = name,gain
        return best

    def forget(self,alias,name):
        """Remove one demonstration without touching stored facts."""
        if name not in self._records.get(alias,{}):
            return False
        self._remove(alias,name)
        if self._records[alias]:
            self._refresh(alias)
        else:
            del self._records[alias]
            del self._counts[alias]
            del self.candidates[alias]
        return True

    def _group_facts(self):
        # Slots 0..2 are the original relations. Keep out-of-catalog cities verbatim.
        slots = {r:i+3 for i,r in enumerate(self._columns)}
        groups = {}
        for (name,r),city in self.data.items():
            groups.setdefault(name,[]).extend((slots.get(r,r),self._codes.get(city,city)))
        return groups

    def _read_groups(self,groups):
        for name,row in groups.items():
            if not isinstance(row,list) or len(row)%2:
                raise ValueError('expected slot and city pairs')
            for slot,value in zip(row[::2],row[1::2]):
                if type(slot) is not int or not 0<=slot<len(self._columns)+3:
                    raise ValueError('invalid slot index')
                if type(value) is int and 1<=value<=len(self.cities):
                    value = self.cities[value-1]
                if not isinstance(value,str):
                    raise ValueError('invalid city index')
                yield name,slot if slot<3 else self._columns[slot-3],value

    def save(self,path,*,legacy=False):
        """Explicit local snapshot, including demonstrations. No derived scores."""
        records = self.evidence if legacy else {
            a:{n:r.hex() for n,r in rows.items()} for a,rows in self._records.items()}
        state = dict(version=1 if legacy else 2,cities=self.cities,error=self.error,threshold=self.threshold,
                     unknown_prior=self.unknown_prior,labels=sorted(self.labels) if legacy else self._columns,
                     facts=[[n,r,v] for (n,r),v in self.data.items()] if legacy else self._group_facts(),
                     evidence=records)
        if self.feedback_bytes is not None:
            if legacy:
                raise ValueError('legacy format cannot preserve feedback budget and eviction order')
            state.update(version=3,feedback_bytes=self.feedback_bytes,
                         policy=self.policy_name,age=list(self._age))
        dest = Path(path)
        with NamedTemporaryFile(dir=dest.parent,delete=False) as f:
            tmp = Path(f.name)
            try:
                f.write(json.dumps(state,sort_keys=True,allow_nan=False,
                                   separators=None if legacy else (",",":")).encode())
                f.close()
                tmp.replace(dest)
            finally:
                tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls,path):
        state = json.loads(Path(path).read_text(encoding='utf8'))
        if state['version'] not in (1,2,3):
            raise ValueError('unsupported snapshot version')
        options = {}
        if state['version']==3:
            if type(state['feedback_bytes']) is not int:
                raise ValueError('invalid snapshot budget')
            options = dict(feedback_bytes=state['feedback_bytes'],policy=state['policy'])
        m = cls(state['cities'],error=state['error'],threshold=state['threshold'],
                unknown_prior=state['unknown_prior'],**options)
        for label in state['labels']:
            if not re.fullmatch(LABEL,label) or not m.novel(label):
                raise ValueError('invalid relation')
            if label in m.labels:
                raise ValueError('duplicate relation')
            m.labels.add(label)
            m._columns.append(label)
        facts = state['facts'] if state['version']==1 else m._read_groups(state['facts'])
        for name,slot,value in facts:
            valid = (type(slot) is int and 0<=slot<3) or slot in m.labels
            if not valid or not re.fullmatch(PERSON,name) or not re.fullmatch(PERSON,value):
                raise ValueError('invalid fact')
            if (name,slot) in m.data:
                raise ValueError("duplicate fact")
            m.data[name,slot] = value
        for alias,entries in state['evidence'].items():
            m.pool(alias)
            for name,item in entries.items():
                if not re.fullmatch(PERSON,name):
                    raise ValueError('invalid person')
                if state['version']==1:
                    answer,values = item
                    if (answer not in m.cities or not values or not values.keys()<=m.labels or
                            any(v not in m.cities for v in values.values())):
                        raise ValueError('invalid demonstration')
                    record = m._pack(answer,values)
                else:
                    record = bytes.fromhex(item)
                    codes = m._fields(record)
                    if (len(record)%m._width or not 2<=len(codes)<=len(m.labels)+1
                            or not codes[0] or not codes[-1] or max(codes)>len(m.cities)):
                        raise ValueError('invalid packed demonstration')
                m._put(alias,name,record)
            if entries:
                m._refresh(alias)
        if state['version']==3:
            order = dict.fromkeys(tuple(key) for key in state['age'])
            if (order.keys()!=m._age.keys() or len(order)!=len(state['age'])
                    or m.used_bytes>m.feedback_bytes):
                raise ValueError('invalid eviction order or budget')
            m._age = order
            # JSON keys are sorted on disk. Replay the persisted observation order.
            restored = {}
            for alias,name in order:
                restored.setdefault(alias,{})[name] = m._records[alias][name]
            m._records = restored
            for alias in restored:
                m._refresh(alias)
        return m
