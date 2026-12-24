"""Streaming, structured events. Only a learned write decision changes the store."""
from taijiflow.assets import RETRIEVAL as ASSETS
from pathlib import Path
from taijiflow.retrieval.memory.pair_memory import PairMemory, N, V, check_id

HERE = ASSETS
WIDTH = 16


def encode(source, action, first, second, value):
    for field,limit in zip((source,action,first,second,value),(8,8,N,N,V)):
        check_id(field,limit)
    return f'{source:02} {action:02} {first:02} {second:02} {value:02};\n'


def decode(line):
    if len(line)!=WIDTH or not line.endswith(';\n'):
        raise ValueError('expected a 16-character record')
    fields = tuple(map(int,line[:-2].split()))
    if len(fields)!=5 or encode(*fields)!=line:
        raise ValueError('malformed fields')
    return fields


class SelectiveMemory:
    def __init__(self,gate=None):
        self.gate = (HERE/'write-gate.bin').read_bytes() if gate is None else gate
        if not isinstance(self.gate,bytes) or len(self.gate)!=8:
            raise ValueError('expected 8 bytes of write decisions')
        self.store = PairMemory((HERE/'pair-demo.bin').read_bytes())
        self.pending = ''

    def reset(self):
        self.store = PairMemory(self.store.mapping)
        self.pending = ""

    def feed(self,text):
        text = self.pending+text
        end = len(text)//WIDTH*WIDTH
        self.pending = text[end:]
        for i in range(0,end,WIDTH):
            source,action,a,b,v = decode(text[i:i+WIDTH])
            if self.gate[source] & (1<<action):
                self.store.write(a,b,v)

    def read(self,a,b):
        if self.pending:
            raise ValueError('incomplete record')
        return self.store.read(a,b)
