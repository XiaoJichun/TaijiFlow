"""Learn write/retract/ignore from the answer after a sequence of edits."""
from taijiflow.config import cfg
import json
import torch
from taijiflow.retrieval.memory.edit_memory import POLICY,features,parse,abstract,relation_words,FactMemory

# Every pair describes one relation. Split by phrasing, never by final value.
TRAIN = (
    ('lives in','does not live in'),
    ('resides in','no longer resides in'),
    ('works in','does not work in'),
    ('is employed in','is not employed in'),
    ('was born in','was not born in'),
    ("'s home is in","'s home is not in"),
    ("'s office is in","'s office is not in"),
    ("'s birthplace is","'s birthplace is not"),
    ('lives in',"doesn't live in"),
    ('works in',"doesn't work in"),
    ('was born in',"wasn't born in"),
)
FRAMES = ('{}.', 'It is confirmed that {}.', 'Records confirm that {}.',
          'It is not confirmed that {}.', 'Reports suggest that {}.',
          'It is rumored that {}.', 'It is uncertain whether {}.')


def line(name,verb,city,frame):
    return frame.format(f"{name} {verb} {city}".replace(" 's","'s"))


def train(seed,ordered,shared=True):
    relations = relation_words(FactMemory().weights["write"])
    texts = []
    actions = []
    for pair in TRAIN:
        for polarity,verb in enumerate(pair):
            for j,frame in enumerate(FRAMES):
                words = parse(line('Adam',verb,'Rome',frame),False)[1]
                if shared:
                    words = abstract(words,relations)
                texts.append(features(words,ordered))
                actions.append(polarity if j<3 else 2)
    vocab = sorted(set().union(*texts))
    x = torch.tensor([[row.count(w) for w in vocab] for row in texts],dtype=torch.float)
    truth = torch.tensor(actions)
    w = torch.nn.Parameter(torch.zeros(len(vocab),3))
    b = torch.nn.Parameter(torch.zeros(3))
    opt = torch.optim.Adam([w,b],lr=cfg.retrieval.edit.lr)
    rng = torch.Generator().manual_seed(cfg.retrieval.edit.seed_offset+seed)
    for _ in range(cfg.retrieval.edit.steps):
        # One pre-addressed relation, four possible cities and an empty state.
        idx = torch.randint(len(texts),(cfg.retrieval.batch_size,5),generator=rng)
        values = torch.randint(4,idx.shape,generator=rng)
        target = torch.randint(5,(cfg.retrieval.batch_size,),generator=rng)
        state = torch.nn.functional.one_hot(target,5).float()
        empty = state.new_tensor([0,0,0,0,1])
        prob = (x@w+b).softmax(-1)[idx]
        for row,value,p in zip(idx.T,values.T,prob.unbind(1)):
            # Synthetic oracle is used only to produce the final answer.
            act = truth[row]
            target = torch.where(act==0,value,torch.where((act==1)&(target==value),4,target))
            one = torch.nn.functional.one_hot(value,5).float()
            matched = (state*one).sum(1,keepdim=True)
            state = state+p[:,:1]*(one-state)+p[:,1:2]*matched*(empty-one)
        loss = -state.gather(1,target[:,None]).clamp_min(1e-10).log().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return dict(abstract=shared,ordered=ordered,bias=b.detach().tolist(),weights=dict(zip(vocab,w.detach().tolist())))


if __name__=='__main__':
    torch.set_num_threads(cfg.experiment.threads)
    POLICY.write_text(json.dumps(train(0,True),indent=2)+'\n')
