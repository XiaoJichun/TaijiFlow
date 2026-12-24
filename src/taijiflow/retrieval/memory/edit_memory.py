"""Learned edit policy for controlled English, with frozen fact addresses."""
from taijiflow.assets import RETRIEVAL as ASSETS
import json
from pathlib import Path
from taijiflow.retrieval.memory.fact_memory import FactMemory,parse,WRITE_FILLER,NEUTRAL

POLICY = (ASSETS / 'edit_weights.json')


ALIASES = {'live':'lives','work':'works','reside':'resides'}


def relation_words(write):
    return (set(write)-WRITE_FILLER) | set(ALIASES)


def abstract(words,relations):
    return ['<relation>' if w in relations else w for w in words if w not in NEUTRAL and w not in {'city','of','into'}]


def features(words,ordered):
    if not ordered:
        return words
    return words+[a+' '+b for a,b in zip(words,words[1:])]


class EditMemory(FactMemory):
    def __init__(self,policy=None):
        super().__init__()
        self.policy = json.loads(POLICY.read_text()) if policy is None else policy

    def add(self,text):
        if '?' in text:
            return False
        (name,city),words = parse(text,False)
        table = self.policy['weights']
        # The existing address router only needs the relation, not its polarity.
        terms = [ALIASES.get(w,w) for w in words]
        write = self.weights['write']
        slots = {max(range(3),key=write[w].__getitem__) for w in terms
                 if w in write and w not in WRITE_FILLER}
        if len(slots)!=1:
            return False
        if self.policy.get('abstract'):
            words = abstract(words,relation_words(write))
        if any(w not in table and w not in NEUTRAL for w in words):
            return False
        key = name,slots.pop()
        action = self.decide(words)
        if action==0:
            self.data[key] = city
            return True
        if action==1 and self.data.get(key)==city:
            del self.data[key]
            return True
        return False

    def decide(self,words):
        table = self.policy['weights']
        scores = self.policy['bias'].copy()
        for feature in features(words,self.policy['ordered']):
            if feature in table:
                for i,weight in enumerate(table[feature]):
                    scores[i] += weight
        return max(range(3),key=scores.__getitem__)


# A transparent baseline with the same normalization and address/value checks.
class CueRules(EditMemory):
    def decide(self,words):
        if (set(words)&{'rumored','uncertain','suggest'} or
                ('not','confirmed') in zip(words,words[1:])):
            return 2
        return int(bool(set(words)&{'not','no','t'}))
