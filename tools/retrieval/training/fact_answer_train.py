"""Train matched literal and copy replies on a private copy of the LM."""
from taijiflow.config import cfg
from random import Random
import torch
import torch.nn.functional as F
from taijiflow.retrieval.memory.fact_answer import load,prompt,BASE,ANSWER,COPY,decode,STEMS
from tools.retrieval.training.fact_train import QUESTIONS

NAMES = 'Adam Alice Bob Henry Sarah John Leo Sam Jane Rose Mary James Tom Jacob Lucy Nora'.split()
PLACES = 'Rome Lisbon Naples Perth Salem Athens Austin Dallas Miami Bristol Dundee Geneva Venice Dover Oxford Leeds'.split()


def reply(relation,city):
    return 'I do not know.' if city is None else STEMS[relation]+' '+city+'.'


def train(copy,seed=cfg.retrieval.seed,steps=cfg.retrieval.answer_steps):
    torch.manual_seed(seed)
    model,chars = load(BASE)
    model.train()
    rng = Random(cfg.retrieval.answer_seed_offset+seed)
    idx = {c:i for i,c in enumerate(chars)}
    opt = torch.optim.AdamW(model.parameters(),lr=cfg.retrieval.lr)
    for step in range(steps):
        batch = []
        offsets = []
        for _ in range(cfg.retrieval.answer_batch):
            r = rng.randrange(3)
            q = rng.choice(QUESTIONS[r]).format(n=rng.choice(NAMES))
            city = rng.choice(PLACES) if rng.random()>cfg.retrieval.answer_missing_rate else None
            prefix = prompt(q,city,copy)
            s = prefix+reply(r,COPY if city and copy else city)+'\n'
            batch.append(torch.tensor([idx[c] for c in s]))
            offsets.append(len(prefix)-1)
        tokens = torch.nn.utils.rnn.pad_sequence(batch,batch_first=True,padding_value=-1)
        logits = model(tokens[:,:-1].clamp_min(0))
        target = tokens[:,1:].clone()
        target[torch.arange(target.size(1))[None,:]<torch.tensor(offsets)[:,None]] = -1
        loss = F.cross_entropy(logits.flatten(0,1),target.flatten(),ignore_index=-1)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.retrieval.clip_norm,error_if_nonfinite=True)
        opt.step()
    print(seed,copy,loss.item(),flush=True)
    return model.eval(),chars


if __name__=='__main__':
    torch.set_num_threads(cfg.experiment.threads)
    model,chars = train(True)
    torch.save(dict(weights=model.state_dict(),chars=chars,kind='wide_localpair'),ANSWER)
    print(decode(model,chars,[('Where does Mira live?','Bern'),('Where does Mira work?','Rome'),
                              ('Where was Iris born?','Prague'),('Where does Mira live?',None)]))
