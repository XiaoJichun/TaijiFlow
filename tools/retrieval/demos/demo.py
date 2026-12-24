"""Use an already trained memory model, without consulting the true alias map."""
from taijiflow.config import cfg
from taijiflow.assets import RETRIEVAL as ASSETS
from pathlib import Path
from taijiflow.retrieval.models.routing import K, V, build, torch
from taijiflow.retrieval.models.lookup import Lookup
from taijiflow.retrieval.models.revision import EditableMemory


@torch.inference_mode()
def demo():
    torch.set_num_threads(cfg.experiment.threads)
    model = build('memory')
    model.load_state_dict(torch.load((ASSETS / 'memory-demo.pt'),
                                     weights_only=True,map_location='cpu'))
    model.eval()
    # Queries 32..63 are distinct symbols. Use a full bank so all have answers.
    keys = torch.arange(K)
    values = (keys*5+3) % V
    query = torch.tensor([53])
    dense = table = None
    small = Lookup(model)
    editor = EditableMemory(model, hard=True)
    state = editor.empty(1)
    for k,v in zip(keys.split(1),values.split(1)):
        editor.write(state,k,v)
        _,dense = model.step(k,v,dense,False)
        _,table = small.step(k,v,table,False)
    answer,_ = model.step(query,None,dense)
    compact,_ = small.step(query,None,table)
    key = small.ids[query-K].item()
    print(f'query={query.item()} learned_key={key} value={values[key].item()} '
          f'memory={answer.argmax(-1).item()} lookup={compact.item()}')
    assert answer.argmax(-1).item()==compact.item()==values[key].item()
    # Correct a known write key and check all 31 other aliases.
    queries = torch.arange(K,2*K)[None]
    before = editor.read(state,queries)
    new = (values[key:key+1]+1)%V
    write_key = torch.tensor([key])
    editor.write(state,write_key,new)
    small.step(write_key,new,table,False)
    after = editor.read(state,queries)
    other = queries[0]!=query.item()
    assert torch.equal(before[:,other],after[:,other])
    revised = editor.read(state,query).argmax(-1)
    assert revised.item()==small.step(query,None,table)[0].item()==new.item()
    print(f'after overwrite={revised.item()}, other 31 logits unchanged')


if __name__=='__main__':
    demo()
