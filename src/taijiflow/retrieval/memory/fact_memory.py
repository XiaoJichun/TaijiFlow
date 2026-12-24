"""Controlled English fact memory. Deployment uses only the standard library."""
from taijiflow.assets import RETRIEVAL as ASSETS
import json
import re
from pathlib import Path

# In this domain every question asks for a city. These words carry no relation.
QUESTION_FILLER = set("where what which in the is was does s of city can you tell me please about name for a".split())
WRITE_FILLER = set("s in is was of it the into city that whether records confirm confirmed reports suggest rumored uncertain".split())
NEUTRAL = set("currently now calls has an originally first the today at present once located based".split())
WEIGHTS = (ASSETS / 'fact_weights.json')
WORDS = re.compile('[a-zA-Z]+')


def parse(text,question):
    # One unprefixed proper name in a question, name then city in a statement.
    # Capitalized function words at the start are ignored.
    tokens = WORDS.findall(text)
    if tokens and tokens[0].lower() in ('where','what','which','in','as','the','a','it','according','records','reports','does','is','can'):
        tokens[0] = tokens[0].lower()
    names = [x for x in tokens if x.istitle()]
    if len(names)!=(1 if question else 2):
        raise ValueError('expected one capitalized name plus a city for statements')
    return names,[x.lower() for x in tokens if not x.istitle()]


# Only explicit, whole-sentence denials can clear a value. Hearsay and
# unsupported constructions must not become destructive edits.
DENIALS = (
    (r"(?:no longer lives|does not live|doesn't live|no longer resides) in", "lives in"),
    (r"(?:no longer works|does not work|doesn't work|is not employed) in", "works in"),
    (r"(?:was not|wasn't) born in", "was born in"),
)


def denied_fact(text):
    for phrase,positive in DENIALS:
        m = re.fullmatch(r"([A-Z][a-z]+) "+phrase+r" ([A-Z][a-z]+)\.?",text.strip())
        if m:
            return f"{m[1]} {positive} {m[2]}."
    return None


class FactMemory:
    def __init__(self,weights=None):
        self.weights = json.loads(WEIGHTS.read_text()) if weights is None else weights
        self.data = {}

    def route(self,text,question=False):
        names,words = parse(text,question)
        table = self.weights['query' if question else 'write']
        if self.weights.get('filtered'):
            if question:
                words = [w for w in words if w not in QUESTION_FILLER]
            elif '?' in text or not any(w in table and w not in WRITE_FILLER for w in words):
                return names,None,[]
            if not any(w in table for w in words) or any(w not in table and w not in NEUTRAL for w in words):
                return names,None,[]
        logits = [-x for x in self.weights['offset']] if question else [0.]*4
        for word in words:
            if word in table:
                for i,x in enumerate(table[word]):
                    logits[i] += x
        slot = max(range(len(logits)),key=logits.__getitem__)
        return names,slot,logits

    def add(self,text):
        denial = denied_fact(text)
        (name,city),slot,_ = self.route(denial or text)
        if slot in (None,3):
            return False
        if denial:
            if self.data.get((name,slot))!=city:
                return False
            del self.data[name,slot]
            return True
        self.data[name,slot] = city
        return True

    def ask(self,text):
        (name,),slot,_ = self.route(text,True)
        return self.data.get((name,slot))
