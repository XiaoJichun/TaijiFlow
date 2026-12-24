"""Reproduce the previous byte-slice implementation for paired regression tests."""
import csv
import random
import statistics
import sys
import time
from pathlib import Path
from taijiflow.lm.memory.compact_address import Hybrid, memory_for


class Previous(Hybrid):
    def put(self, key, value):
        i, tag = self.address(key)
        p, shift = divmod(27 * i, 8)
        word = int.from_bytes(self.entries[p:p+5], 'little')
        rest, first = divmod((word >> shift) & self.mask, self.radix)
        state, second = divmod(rest, self.radix)
        new = tag + value
        # 8 protects the newest record. 1..7 protect the older one.
        if tag <= first < tag + 65:
            if first == new:
                state = 8
            elif state == 8:
                state = 0
        elif tag <= second < tag + 65:
            state = 8 if second == new else (7 if state == 8 else 0)
            second = first
        elif state in range(1, 8):
            state -= 1
        else:
            second = first
            state = 7 if state == 8 else 0
        packed = (state * self.radix + second) * self.radix + new
        word = (word & ~(self.mask << shift)) | (packed << shift)
        self.entries[p:p+5] = word.to_bytes(5, 'little')

    def get(self, key):
        i, tag = self.address(key)
        p, shift = divmod(27 * i, 8)
        word = int.from_bytes(self.entries[p:p+5], 'little')
        rest, first = divmod((word >> shift) & self.mask, self.radix)
        state, second = divmod(rest, self.radix)
        if tag <= first < tag + 65:
            self.trusted = state == 8
            return first - tag
        self.trusted = 0 < state < 8
        return second - tag if tag <= second < tag + 65 else -1


def compare(tokens):
    old, new = Previous(), Hybrid()
    for i, token in enumerate(tokens):
        a, b = old.step(token), new.step(token)
        assert (a, old.confirmed(a)) == (b, new.confirmed(b)), i
        if i % 1024 == 0:
            assert old.entries == new.entries
    assert old.entries == new.entries


def interleaved(rng):
    old, new = Previous(), Hybrid()
    # Adjacent packed windows overlap, including at the last bucket.
    for _ in range(10000):
        key = rng.randrange(Hybrid.width-1)
        for m in (old, new):
            m.get(key)
            m.put(key+1, 64)
            m.put(key, 0)
        assert old.entries == new.entries


def measure(factory, seq):
    start = time.perf_counter_ns()
    for _ in range(8):
        bank = factory()
        for c in seq:
            v = bank.step(c)
            bank.confirmed(v)
    return (time.perf_counter_ns()-start)/(8*len(seq)*1000)


if __name__ == '__main__':
    rng = random.Random(23)
    text = Path(sys.argv[1]).read_text()
    vocab = sorted(set(text))
    assert len(vocab) == 65
    samples = dict(random=rng.choices(range(65), k=131072),
                   repeated=list(range(17))*7711,
                   shakespeare=list(map(vocab.index, text)))
    interleaved(rng)
    for name, seq in samples.items():
        compare(seq)
        print(name, len(seq), 'passed', flush=True)
    modes = dict(previous=Previous, hybrid=Hybrid, renew=lambda: memory_for('renew'))
    with open('hybrid_speed.csv','w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['stream','round','mode','us_per_token'])
        for name, seq in samples.items():
            times = {k: [] for k in modes}
            for i in range(9):
                order = list(modes)
                rng.shuffle(order)
                for k in order:
                    t = measure(modes[k],seq[:4096])
                    writer.writerow([name,i,k,t])
                    times[k].append(t)
            print(name,{k:statistics.median(v) for k,v in times.items()})
