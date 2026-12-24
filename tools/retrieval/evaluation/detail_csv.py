"""Compressed detailed runs. Summary CSVs stay plain for quick inspection."""
from contextlib import contextmanager
import gzip
from io import TextIOWrapper
from pathlib import Path


@contextmanager
def detail_csv(name, mode='r'):
    path = Path(str(name)+'.gz')
    if mode=='r':
        opener = gzip.open if path.exists() else open
        with opener(path if path.exists() else name,'rt',encoding='utf-8',newline='') as f:
            yield f
    elif mode=='w':
        with gzip.GzipFile(path,'wb',mtime=0) as compressed:
            with TextIOWrapper(compressed,encoding='utf-8',newline='') as f:
                yield f
    else:
        raise ValueError(mode)
