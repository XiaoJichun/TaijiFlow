"""Controlled-English answers. A separate TaijiFlow checkpoint learns reply wording."""
from taijiflow.config import cfg
from taijiflow.assets import RETRIEVAL as ASSETS
import argparse
from pathlib import Path
from taijiflow.retrieval.memory.fact_memory import FactMemory
from taijiflow.retrieval.memory.edit_memory import EditMemory,CueRules
from taijiflow.retrieval.memory.dynamic_memory import DynamicMemory

HERE = ASSETS
BASE = HERE.parent/'lm/wide_localpair-0.pt'
ANSWER = HERE/'fact-answer.pt'
COPY = '$'
STEMS = ('They live in','They work in','They were born in')
PROBES = ('Where does Mira live?', 'Where does Mira work?', 'Where was Mira born?')


def direct(memory,question,city):
    # Slot numbers differ between checkpoints. Use the deployed question router.
    if city is None:
        return 'I do not know.'
    slot = memory.route(question,True)[1]
    for probe,stem in zip(PROBES,STEMS):
        if memory.route(probe,True)[1]==slot:
            return stem+' '+city+'.'
    return city+'.'


def checked(memory,question,city,answer):
    expected = direct(memory,question,city)
    if not city or answer==expected:
        return expected
    return city+'.'


def load(path):
    import torch
    from taijiflow.lm.models.backbones import build
    ck = torch.load(path,map_location='cpu',weights_only=True)
    model = build('wide_localpair',len(ck['chars']))
    model.load_state_dict(ck['weights'])
    return model.eval(),ck['chars']


def prompt(question,city,copy=True):
    if COPY in question or '\n' in question:
        raise ValueError('expected one question without reserved characters')
    return ('?' if city is None else COPY if copy else city)+' '+question+'\n'


def decode(model,chars,examples,copy=True):
    import torch
    with torch.inference_mode():
        return _decode(torch,model,chars,examples,copy)


def _decode(torch,model,chars,examples,copy):
    # Keep padding after the generation point; the backbone is causal.
    idx = {c:i for i,c in enumerate(chars)}
    prompts = [prompt(q,v,copy) for q,v in examples]
    start = torch.tensor(list(map(len,prompts)))
    n = len(examples)
    tokens = torch.zeros(n,int(start.max())+38,dtype=torch.long)
    for i,s in enumerate(prompts):
        tokens[i,:len(s)] = torch.tensor([idx[c] for c in s])
    done = torch.zeros(n,dtype=torch.bool)
    for j in range(cfg.retrieval.answer_length):
        end = start+j
        out = model(tokens[:,:int(end.max())])
        nxt = out[torch.arange(n),end-1].argmax(1)
        tokens[torch.arange(n),end] = nxt
        done |= nxt==idx['\n']
        if done.all():
            break
    answers = []
    for row,pos,(_,city) in zip(tokens,start,examples):
        raw = ''.join(chars[i] for i in row[pos:]).split('\n')[0]
        answers.append(raw.replace(COPY,city or '') if copy else raw)
    return answers


class Assistant:
    def __init__(self,use_model=True,edits="original"):
        self.memory = {'original':FactMemory,'learned':EditMemory,'rules':CueRules,'dynamic':DynamicMemory}[edits]()
        self.model,self.chars = load(ANSWER) if use_model else (None,None)

    def answer(self,question):
        city = self.memory.ask(question)
        if isinstance(self.memory,DynamicMemory) and city is not None:
            (name,),label,_ = self.memory.route(question,True)
            if isinstance(label,str):
                return f"{name}'s {label} is in {city}."
        if city is None or self.model is None:
            return direct(self.memory,question,city)
        answer = decode(self.model,self.chars,[(question,city)])[0]
        return checked(self.memory,question,city,answer)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--direct',action='store_true',help='Render the retrieved relation without loading the LM')
    parser.add_argument('--edits',choices=['original','learned','rules','dynamic'],default=cfg.retrieval.edits)
    parser.add_argument('lines',nargs='*',help='Statements and questions in chronological order')
    args = parser.parse_args()
    if not args.direct:
        import torch
        torch.set_num_threads(cfg.experiment.threads)
    assistant = Assistant(not args.direct,args.edits)
    for line in args.lines or ['Mira lives in Paris.', 'Mira works in Oslo.',
                               'Mira now resides in Bern.', 'Mira no longer lives in Paris.',
                               'Where does Mira live?', 'Mira no longer lives in Bern.',
                               'Where does Mira live?', 'Where does Mira work?']:
        if line.endswith('?'):
            print(line,assistant.answer(line))
        else:
            assistant.memory.add(line)
