"""Exact quotient tags and two-way replacement for the 65-symbol LM."""
from taijiflow.config import cfg
from array import array
from struct import Struct
import torch

TABLE_BYTES = cfg.memory.table_bytes

MODES = ('direct','pair','protected')


class Compact:
    vocab = 65

    def __init__(self,mode):
        if mode not in MODES+('credit','renew'):
            raise ValueError(mode)
        self.mode = mode
        self.ways = 1 if mode == 'direct' else 2
        self.width = TABLE_BYTES // (2*self.ways)
        self.entries = array('H',[0])*(TABLE_BYTES//2)
        assert self.entries.itemsize==2
        self.key = self.count = 0

    @property
    def capacity(self):
        return self.width * self.ways

    def address(self,key):
        tag,r = divmod(key,self.width)
        # For each tag this cyclic shift is a permutation of bucket indices.
        return (r+tag*1597)%self.width, (tag+1)*65

    def put(self,key,value):
        i,tag = self.address(key)
        a = self.entries
        first = a[i]
        if self.mode in ('credit','renew'):
            j = i+self.width
            second = a[j]
            if tag<=first&8191<tag+65:
                hit = first
            elif tag<=second&8191<tag+65:
                hit = second
                a[j] = first
            else:
                hit = 0
                # Break ties by recency. A protected survivor ages per collision.
                survivor = first if first>>13 >= second>>13 else second
                a[j] = survivor-8192 if survivor>>13 else survivor
            score = 0
            if (hit&8191)==tag+value:
                score = 7 if self.mode=='renew' else min(7,(hit>>13)+3)
            a[i] = (score<<13)|(tag+value)
            return
        if self.mode!='direct' and first and not tag<=first<tag+65:
            j = i+self.width
            second = a[j]&8191
            age = a[j]>>13
            if self.mode=='pair' or not second or tag<=second<tag+65:
                a[j] = first
            else:
                # Refresh the protected slot every eighth new collision.
                age = (age+1)%8
                a[j] = (age<<13) | (second if age else first)
        a[i] = tag+value

    def confirmed(self,value):
        """Call immediately after step with the returned value."""
        if value<0 or self.mode not in ('credit','renew'):
            return False
        i,tag = self.address(self.key)
        entry = self.entries[i]
        if (entry&8191)!=tag+value:
            entry = self.entries[i+self.width]
        return bool(entry>>13)

    def get(self,key):
        i,tag = self.address(key)
        value = (self.entries[i]&8191)-tag
        if 0<=value<65:
            return value
        if self.mode!='direct':
            value = (self.entries[i+self.width]&8191)-tag
            if 0<=value<65:
                return value
        return -1

    def step(self,token):
        token = int(token)
        if not 0<=token<65:
            raise ValueError('expected symbol 0..64')
        if self.count==3:
            self.put(self.key,token)
        self.count = min(3,self.count+1)
        self.key = (65*self.key+token)%274625
        return self.get(self.key) if self.count==3 else -1


def compact_lookup(x,mode):
    result = []
    for row in x.tolist():
        memory = memory_for(mode)
        result.append([memory.step(t) for t in row])
    return torch.tensor(result,dtype=torch.long)


DENSE = ('dense11','dense12')


class Dense(Compact):
    """65-symbol exact tags, packed into the configured byte buffer."""
    def __init__(self,mode):
        if mode not in DENSE:
            raise ValueError(mode)
        self.mode = mode
        self.entries = bytearray(TABLE_BYTES)
        self.bits,self.ways = (11,1) if mode=='dense11' else (12,2)
        self.width = len(self.entries)*8//(self.bits*self.ways)
        self.mask = (1<<self.bits)-1
        self.key = self.count = 0
        assert (274624//self.width+2)*65-1<=self.mask

    def _load(self,index):
        start,shift = divmod(self.bits*index,8)
        data = self.entries
        word = data[start] | (data[start+1]<<8)
        if shift+self.bits>16:
            word |= data[start+2]<<16
        return (word>>shift)&self.mask

    def _store(self,index,value):
        start,shift = divmod(self.bits*index,8)
        data = self.entries
        diff = (self._load(index)^value)<<shift
        data[start] ^= diff&255
        data[start+1] ^= (diff>>8)&255
        if shift+self.bits>16:
            data[start+2] ^= diff>>16

    def put(self,key,value):
        i,tag = self.address(key)
        new = tag+value
        if self.ways==1:
            self._store(i,new)
            return
        # Adjacent slots share a byte. The front slot owns its low nibble.
        p = 3*i
        a = self.entries
        middle = a[p+1]
        first = a[p] | ((middle&15)<<8)
        if first and not tag<=first<tag+65:
            middle = (first&15)<<4
            a[p+2] = first>>4
        a[p] = new&255
        a[p+1] = (middle&240)|(new>>8)

    def get(self,key):
        i,tag = self.address(key)
        if self.ways==1:
            value = self._load(i)-tag
        else:
            p = 3*i
            a = self.entries
            middle = a[p+1]
            value = (a[p] | ((middle&15)<<8))-tag
            if not 0<=value<65:
                value = ((middle>>4) | (a[p+2]<<4))-tag
        return value if 0<=value<65 else -1


LOW_PROBABILITY = cfg.memory.low_probability
PACKED = ('hybrid','lanes','fixed26','local26','bounded28','fixed29','tier29','error29')
CONFIRMABLE = ('credit','renew') + PACKED


def memory_for(mode):
    if mode in ('fixed29','tier29','error29'):
        return Tier29(mode)
    if mode == 'bounded28':
        return Bounded28()
    if mode in ('local26','fixed26'):
        return Local26(mode)
    if mode in ("hybrid", "lanes"):
        return Hybrid(mode)
    return Dense(mode) if mode in DENSE else Compact(mode)


class Hybrid(Compact):
    """Two exact records share one expiring confirmation in 27 bits."""
    candidate = None  # Only error-aware tables reserve a pending state.
    _window = Struct("<IB")
    ways = 2
    bits = 27
    full = cfg.memory.protection.hybrid
    width = (TABLE_BYTES - 5) * 8 // bits + 1
    radix = (274624 // width + 1) * 65 + 1
    mask = (1 << 27) - 1
    assert (full+1) * radix**2 <= mask + 1

    def __init__(self, mode='hybrid'):
        if mode not in ('hybrid', 'lanes'):
            raise ValueError(mode)
        self.mode = mode
        self.entries = bytearray(TABLE_BYTES)
        self.key = self.count = 0
        self.trusted = False
        self._pending = None

    def address(self, key):
        q, r = divmod(key, self.width)
        return (r + q * 1597) % self.width, q * 65 + 1

    def put(self, key, value):
        # Any write invalidates the cached window, even in a neighbor bucket.
        if self._pending is None or self._pending[0] != key:
            self.get(key)
        _, p, shift, word, tag, first, second, state = self._pending
        self._pending = None
        new = tag + value
        # Full protects the newest record, lower positive levels the older.
        full = self.full
        if tag <= first < tag + 65:
            if first == new:
                state = full
            elif state == full or state == self.candidate:
                state = 0
        elif tag <= second < tag + 65:
            state = full if second == new else (full - 1 if state == full else 0)
            second = first
        elif state == 0 and self.mode == 'lanes' and second:
            # Keep a representative of each quotient parity when possible.
            # A tie evicts the older record. Protected states take precedence.
            lane = (tag - 1) // 65 & 1
            if (first - 1) // 65 & 1 != lane or (second - 1) // 65 & 1 == lane:
                second = first
        elif state == self.candidate:
            # A surprising but unconfirmed first record moves to the slow slot.
            second = first
            state = full + self.grace
        elif state > full:
            # Temporary residency does not count as a confirmed prediction.
            state = state - 1 if state > full + 1 else 0
        elif 0 < state < full:
            # Decay on competition within the protected key's subgroup.
            if self.mode != 'local26' or ((second - 1)//65 - (tag - 1)//65) % 4 == 0:
                state -= 1
        else:
            second = first
            if state == full:
                state = full - 1
            elif self.mode == 'tier29' and first and ((first - 1)//65 + p) % 8 == 0:
                # Give a deterministic subset of displaced keys a slow slot.
                state = full + self.grace
            else:
                state = 0
        if state == 0 and self.mode == 'error29' and self.surprising:
            state = self.candidate
        packed = (state * self.radix + second) * self.radix + new
        word = (word & ~(self.mask << shift)) | (packed << shift)
        self._window.pack_into(self.entries, p, word & 0xffffffff, word >> 32)

    def get(self, key):
        i, tag = self.address(key)
        p, shift = divmod(self.bits * i, 8)
        low, high = self._window.unpack_from(self.entries, p)
        word = low | (high << 32)
        rest, first = divmod((word >> shift) & self.mask, self.radix)
        state, second = divmod(rest, self.radix)
        self._pending = (key, p, shift, word, tag, first, second, state)
        full = self.full
        if tag <= first < tag + 65:
            self.trusted = state == full
            return first - tag
        self.trusted = 0 < state < full
        return second - tag if tag <= second < tag + 65 else -1

    def confirmed(self, value):
        return value >= 0 and self.trusted


class Local26(Hybrid):
    """26-bit buckets with four levels of local competition protection."""
    bits = 26
    full = cfg.memory.protection.local26
    width = (TABLE_BYTES - 5) * 8 // bits + 1  # full five-byte window
    radix = (274624 // width + 1) * 65 + 1
    mask = (1 << bits) - 1
    assert (full + 1) * radix**2 <= mask + 1

    def __init__(self, mode='local26'):
        if mode not in ('local26','fixed26'):
            raise ValueError(mode)
        super().__init__()
        self.mode = mode


class Bounded28(Hybrid):
    """Count every new competing key, with a longer finite protection budget."""
    bits = 28
    full = cfg.memory.protection.bounded28
    width = (TABLE_BYTES - 5) * 8 // bits + 1
    radix = (274624 // width + 1) * 65 + 1
    mask = (1 << bits) - 1
    assert (full + 1) * radix**2 <= mask + 1

    def __init__(self):
        super().__init__()
        self.mode = 'bounded28'


class Tier29(Hybrid):
    """A fast slot and a slow slot with separate residency and trust."""
    bits = 29
    full = cfg.memory.protection.tier29
    grace = cfg.memory.protection.tier29_grace
    candidate = full + grace + 1
    width = (TABLE_BYTES - 5) * 8 // bits + 1
    radix = (274624 // width + 1) * 65 + 1
    mask = (1 << bits) - 1
    assert (candidate + 1) * radix**2 <= mask + 1

    def __init__(self, mode='tier29'):
        if mode not in ('tier29','fixed29','error29'):
            raise ValueError(mode)
        super().__init__()
        self.mode = mode
        self.surprising = False

    def observe(self, token, surprising):
        """Use the previous raw LM prediction of this observed token only."""
        self.surprising = surprising
        try:
            return self.step(token)
        finally:
            self.surprising = False
