"""CPU deployment for two learned 32-symbol fields and 16 discrete values."""
from taijiflow.assets import RETRIEVAL as ASSETS
from array import array
from bisect import bisect_left
from pathlib import Path

N, V = 32, 16
CAPACITY = N*N


def check_id(x, limit):
    if type(x) is not int or not 0 <= x < limit:
        raise ValueError(f'expected integer in [0,{limit})')


class PairMemory:
    """One session. Address maps are immutable and can be shared across sessions."""
    def __init__(self, mapping):
        if not isinstance(mapping,bytes) or len(mapping)!=2*N:
            raise ValueError('expected two byte maps')
        for offset in (0,N):
            if sorted(mapping[offset:offset+N])!=list(range(N)):
                raise ValueError('expected two permutations')
        self.mapping = mapping
        self.data = array('H')
        self.count = 0

    @property
    def payload(self):
        return len(self.data) if isinstance(self.data,bytearray) else self.data.itemsize*len(self.data)

    def write(self, first, second, value):
        check_id(first,N)
        check_id(second,N)
        check_id(value,V)
        key = first*N+second
        if isinstance(self.data,bytearray):
            if self.data[key]==V:
                self.count += 1
            self.data[key] = value
            return
        # Sparse entries stay ordered because the value occupies only the low bits.
        pos = bisect_left(self.data,key*V)
        if pos < self.count and self.data[pos]//V==key:
            self.data[pos] = key*V+value
            return
        self.data.insert(pos,key*V+value)
        self.count += 1
        if self.payload >= CAPACITY:
            dense = bytearray([V])*CAPACITY
            for item in self.data:
                dense[item//V] = item%V
            self.data = dense

    def read(self, first_alias, second_alias):
        check_id(first_alias,N)
        check_id(second_alias,N)
        key = self.mapping[first_alias]*N+self.mapping[N+second_alias]
        if isinstance(self.data,bytearray):
            v = self.data[key]
            if v != V:
                return v
        else:
            pos = bisect_left(self.data,key*V)
            if pos < self.count and self.data[pos]//V==key:
                return self.data[pos]%V
        raise KeyError((first_alias,second_alias))


if __name__ == '__main__':
    m = PairMemory((ASSETS / 'pair-demo.bin').read_bytes())
    key = (7,12)
    # Demo picks its query from the deployed maps. The benchmark uses independent labels.
    query = (m.mapping[:N].index(key[0]),m.mapping[N:].index(key[1]))
    for value in (3,0,15):
        m.write(*key,value)
        print(f'write {key}={value}, query {query} -> {m.read(*query)}, payload={m.payload} B')
