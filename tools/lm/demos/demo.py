"""Stream the demo models with optional recent-character statistics."""
from taijiflow.config import cfg
from taijiflow.assets import LM as ASSETS
import argparse
from pathlib import Path
import torch
from taijiflow.lm.models.checkpoints import load_model
from taijiflow.lm.memory.context import SharedHistory
from taijiflow.lm.models.backbones import T
from taijiflow.lm.memory.streaming import Stream
from taijiflow.lm.memory.recall_cache import Recall,IndexedRecall


@torch.no_grad()
def generate(model,chars,prompt,count,seed,weight,order=4,multiscale=False,stream=False,recall=False,guard=False):
    if not prompt or set(prompt)-set(chars):
        raise ValueError('Supply a nonempty prompt using the training alphabet.')
    context = []
    if recall:
        cache = {'short':lambda: Recall(2048),'long':Recall,'indexed':IndexedRecall}[recall]()
    elif multiscale:
        cache = SharedHistory(weight=weight)
    else:
        cache = SharedHistory((order,),weight=weight,strength=1)
    rng = torch.Generator().manual_seed(seed)
    ids = [chars.index(c) for c in prompt]
    if stream:
        runner = Stream(model,half_life=cfg.experiment.demo.half_life)
        for batch in torch.tensor(ids[:-1],dtype=torch.long).split(128):
            if batch.numel():
                runner(batch[None])
    if recall:
        cache.prime(ids[:-1])
    elif weight:
        cache.history.extend(ids[-cache.capacity-1:-1])
    for x in ids[:-1]:
        context.append(x)
        if len(context)>T:
            context = [x]
    context = [*context,ids[-1]] if len(context)<T else [ids[-1]]
    for _ in range(count):
        logits = runner(torch.tensor([[context[-1]]])) if stream else model(torch.tensor([context]))
        p = logits[0,-1].double().softmax(0)
        if recall:
            p = cache.predict(context[-1],p,guard=guard)
        elif weight:
            p = cache.predict(context[-1],p)
        x = int(torch.multinomial(p,1,generator=rng))
        context = [x] if len(context)==T else context+[x]
        ids.append(x)
    return ''.join(chars[i] for i in ids)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',choices=['pair','mamba','wide','wide_localpair'],default=cfg.experiment.demo.model)
    parser.add_argument('--prompt',default=cfg.experiment.demo.prompt)
    parser.add_argument('--count',type=int,default=cfg.experiment.demo.count)
    parser.add_argument('--seed',type=int,default=cfg.experiment.demo.seed)
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--no-cache',action='store_true')
    options.add_argument('--single-cache',action='store_true')
    options.add_argument('--recall',choices=['short','long','indexed'],help='Learned suffix weights with 2K or 16K history')
    parser.add_argument('--guard',action='store_true',help='Retain at least half the base probability for every character')
    parser.add_argument('--stream',action='store_true',help='Carry model state across blocks')
    args = parser.parse_args()
    if args.guard and not args.recall:
        parser.error('--guard requires --recall')
    if args.stream and args.model=='pair':
        parser.error('--stream supports wide_localpair, wide and mamba')
    torch.set_num_threads(cfg.experiment.threads)
    model,chars = load_model(ASSETS / (args.model+'-0.pt'))
    print(generate(model,chars,args.prompt,args.count,args.seed,0 if args.no_cache else cfg.experiment.demo.cache_weight,
                   multiscale=not args.single_cache,stream=args.stream,recall=args.recall,guard=args.guard))
