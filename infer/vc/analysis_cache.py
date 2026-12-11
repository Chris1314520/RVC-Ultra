"""Small process-local store for deterministic offline analysis, never output PCM."""
from collections import OrderedDict
from hashlib import sha256

def audio_key(array):
    # Include shape and dtype so a byte match cannot reuse a differently interpreted clip.
    if array.ndim != 1 or not array.flags.c_contiguous:
        return None
    return (array.dtype.str, array.shape, sha256(memoryview(array).cast("B")).digest())


class AnalysisCache:
    def __init__(self, max_bytes=64 * 1024 * 1024, max_items=24):
        self.max_bytes = max_bytes
        self.max_items = max_items
        self.bytes = 0
        self.data = OrderedDict()
        self.hits = self.misses = 0

    def clear(self):
        self.data.clear()
        self.bytes = 0

    def get(self, key):
        value = self.data.get(key)
        if value is None:
            self.misses += 1
            return None
        self.data.move_to_end(key)
        self.hits += 1
        return value[0]

    def put(self, key, value, nbytes):
        if nbytes <= 0 or nbytes > self.max_bytes:
            return
        old = self.data.pop(key, None)
        if old is not None:
            self.bytes -= old[1]
        while self.data and (self.bytes + nbytes > self.max_bytes or len(self.data) >= self.max_items):
            _, (_, size) = self.data.popitem(last=False)
            self.bytes -= size
        if self.max_items > 0:
            self.data[key] = (value, nbytes)
            self.bytes += nbytes
