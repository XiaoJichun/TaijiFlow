"""Session-local relation names and query aliases for controlled English."""
import re
from taijiflow.retrieval.memory.edit_memory import EditMemory,parse,abstract
from taijiflow.retrieval.memory.fact_memory import NEUTRAL,QUESTION_FILLER

PERSON = r"[A-Z][a-z]+"
LABEL = r"[a-z]+(?: [a-z]+){0,3}"
FRAME = (r"(?:It is confirmed that |It is not confirmed that |It is rumored that |"
         r"It is uncertain whether |Records confirm that |Reports suggest that )?")
OWNER = rf"(?P<name>{PERSON})'s (?P<label>{LABEL})"
INVERSE = rf"[Tt]he (?P<label>{LABEL}) of (?P<name>{PERSON})"
STATEMENTS = [re.compile(rf"{FRAME}{body} is (?:not |no longer |now )?(?:in )?{PERSON}\.?")
              for body in (OWNER,INVERSE)]
QUESTIONS = [re.compile(rf"(?:Where|What) is {body}\?") for body in (OWNER,INVERSE)]
RESERVED = set('not no longer rumored uncertain confirmed and or is was in that'.split())


def match(text,patterns):
    for pattern in patterns:
        m = pattern.fullmatch(text.strip())
        if m:
            return m
    return None


class DynamicMemory(EditMemory):
    """Old slots are integers. Newly observed relations use exact string keys."""
    def __init__(self):
        super().__init__()
        self.known_words = self.weights['write'].keys() | self.weights['query'].keys() | NEUTRAL | QUESTION_FILLER
        self.labels = set()
        self.candidates = {}

    def novel(self,label):
        # Leave the entire legacy vocabulary to the original router.
        words = set(label.split())
        return not words & RESERVED and not words.issubset(self.known_words)

    def add(self,text):
        m = match(text,STATEMENTS)
        if not m or not self.novel(m['label']):
            return super().add(text)
        label = m['label']
        if label in self.candidates:
            return False  # Learned aliases are read-only.
        # Replace the relation span only. Preserve the negation and its scope.
        start,end = m.span('label')
        normalized = text.strip()[:start]+'relation'+text.strip()[end:]
        (name,city),words = parse(normalized,False)
        words = abstract(words,{'relation'})
        action = self.decide(words)
        key = name,label
        if action==0:
            self.labels.add(label)
            self.data[key] = city
            return True
        if action==1 and self.data.get(key)==city:
            del self.data[key]
            return True
        return False

    def route(self,text,question=False):
        m = match(text,QUESTIONS) if question else None
        if m and self.novel(m['label']):
            label = m['label']
            choices = self.candidates.get(label,set())
            slot = label if label in self.labels else next(iter(choices)) if len(choices)==1 else None
            return [m['name']],slot,[]
        return super().route(text,question)

    def pool(self,alias):
        if not re.fullmatch(LABEL,alias) or not self.novel(alias) or alias in self.labels:
            raise ValueError('expected a new query alias')
        return frozenset(self.candidates.get(alias,self.labels))

    def teach(self,question,answer):
        """Intersect candidate sets using a complete, labeled demonstration."""
        m = match(question,QUESTIONS)
        if not m:
            raise ValueError('expected a possessive or of-question')
        alias = m['label']
        pool = self.pool(alias)
        if not pool or any((m['name'],r) not in self.data for r in pool):
            raise ValueError('incomplete demonstration')
        hits = {r for r in pool if self.data[m['name'],r]==answer}
        if not hits:
            raise ValueError('feedback contradicts the remaining candidates')
        self.candidates[alias] = hits
        return len(hits)

    def suggest(self,alias,people,*,last=False):
        """Minimize expected survivors under a uniform prior on candidate labels."""
        pool = self.pool(alias)
        if not pool or (len(pool)==1 and alias in self.candidates):
            return None
        best,score = None,(0,len(pool)**2+int(len(pool)==1))
        for name in people:
            counts = {}
            for r in pool:
                value = self.data.get((name,r))
                if value is None:
                    break
                counts[value] = counts.get(value,0)+1
            else:
                # With one answer left, only singleton buckets can resolve a label.
                unique = sum(n==1 for n in counts.values()) if last and len(pool)>1 else 0
                cost = (-unique,sum(n*n for n in counts.values()))
                if cost<score:
                    best,score = name,cost
        return best
