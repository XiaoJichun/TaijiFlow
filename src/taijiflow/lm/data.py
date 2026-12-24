"""Read and split the checked Tiny Shakespeare corpus."""
from taijiflow.config import cfg
import hashlib
import torch

HASH = '86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'


def corpus(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=HASH:
        raise ValueError('unexpected corpus')
    text = raw.decode('utf8')
    a,b = int(cfg.training.train_fraction*len(text)),int(cfg.training.validation_end*len(text))
    chars = ''.join(sorted(set(text[:a])))
    ids = {c:i for i,c in enumerate(chars)}
    data = torch.tensor([ids[c] for c in text])
    return chars,data[:a],data[a:b],data[b:]
