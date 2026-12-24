"""Use trained modules without the books, optimization, or a task label."""
from taijiflow.config import cfg
import argparse
from collections import deque
import torch
from taijiflow.lm.continual.book_router import attach
from taijiflow.lm.continual.continual_lm import BOOKS,HERE,T
from taijiflow.lm.models.checkpoints import load_model
from taijiflow.lm.continual.fast_router import EVIDENCE_CAP, load, predict_one


def ensemble(kind,mode):
    model,chars = load_model(HERE/f'{kind}-0.pt')
    models = [model]
    folder = HERE/'adapters'
    if mode=='mixture':
        models.extend(attach(kind,folder/f'{kind}-{name}-0.pt',base=model) for name in BOOKS[1:])
    elif mode=='dual':
        replay,_ = load_model(HERE/f'{kind}-0.pt')
        replay.load_state_dict(torch.load(folder/f'{kind}-replay-0.pt',
                                          weights_only=True,map_location='cpu'))
        models.append(replay)
    elif mode!='base':
        raise ValueError(mode)
    return models,chars


@torch.inference_mode()
def predict(models,ids):
    # A common 48-character reset boundary for all models. Previous blocks only.
    history = deque(maxlen=4)
    for start in range(0,len(ids),T):
        block = ids[start:start+T]
        prior = sum(history,torch.zeros(len(models),dtype=torch.float64))
        weights = (prior/4.).log_softmax(0)
        logits = torch.stack([model(block[None])[0] for model in models])
        logp = logits.double().log_softmax(-1)
        yield (logp+weights[:,None,None]).logsumexp(0),weights.exp()
        if start+T<len(ids):
            target = ids[start+1:start+T+1]
            history.append(logp[:,torch.arange(T),target].sum(-1))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--kind',choices=['pair','mamba'],default=cfg.experiment.adapter_demo.kind)
    p.add_argument('--mode',choices=['base','mixture','dual'],default=cfg.experiment.adapter_demo.mode)
    routing = p.add_mutually_exclusive_group()
    routing.add_argument('--bounded', action='store_true', help='Choose one path with capped history scores')
    routing.add_argument('--fast', action='store_true', help='Choose one path per block')
    p.add_argument('--text',default=cfg.experiment.adapter_demo.text)
    args = p.parse_args()
    torch.set_num_threads(cfg.experiment.threads)
    models,chars = ensemble(args.kind,args.mode)
    if not args.text or set(args.text)-set(chars):
        p.error('Provide a nonempty prompt using the English training alphabet')
    tokens = torch.tensor([chars.index(c) for c in args.text])
    if args.fast or args.bounded:
        if args.mode=='base':
            p.error('--fast or --bounded requires dual or mixture')
        table,h = load()
        cap = EVIDENCE_CAP[args.mode] if args.bounded else None
        outputs = predict_one(models,tokens,table,h[args.mode],cap)
    else:
        outputs = predict(models,tokens)
    for probs,weights in outputs:
        print('weights', [round(p,4) for p in weights.tolist()])
    print('next',[(chars[i],round(probs[-1,i].exp().item(),4))
                  for i in probs[-1].topk(5).indices.tolist()])
