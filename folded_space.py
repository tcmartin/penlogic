"""Small read-only word codes for offline chat. Decoding uses only Python's standard library."""

import json, math, mmap, os, struct, sys, time
from functools import lru_cache
from pathlib import Path
from weight_space import dot, split, ROOT

HEADER = struct.Struct("<4sIII")
NIBBLES = [(2 * (v & 15) - 15, 2 * (v >> 4) - 15) for v in range(256)]


def build(folder, dest, view="mixed256"):
    names = json.loads((folder / "terms.json").read_text())
    if names != json.loads((ROOT / "terms.json").read_text()):
        raise ValueError("Unexpected word order")
    table = (folder / (view + ".bin")).read_bytes()
    width = len(table) // len(names)
    if len(table) != width * len(names):
        raise ValueError("Incomplete table")
    lex = "\n".join(names).encode()
    breadth = json.loads((ROOT / "relations/model-old.json").read_text())["breadth"]
    with dest.open("xb") as f:
        f.write(HEADER.pack(b"PL01", len(names), width, len(lex)))
        f.write(lex)
        f.write(struct.pack("<%df" % len(names), *breadth))
        f.write(table)
    print("packed", view, dest.stat().st_size, "bytes")


class Folded:
    kernel = (1.0,)

    def __init__(self, path):
        with open(path, "rb") as file:
            magic, n, w, size = HEADER.unpack(file.read(HEADER.size))
            if (
                magic != b"PL01"
                or not 1 <= w <= 4096
                or not 1 <= n <= 1000000
                or size > 20000000
                or os.fstat(file.fileno()).st_size != HEADER.size + size + n * (4 + w)
            ):
                raise ValueError("Invalid PenLogic file")
            self.index = {
                x: i for i, x in enumerate(file.read(size).decode().splitlines())
            }
            if len(self.index) != n:
                raise ValueError("Invalid vocabulary")
            self.breadth = struct.unpack("<%df" % n, file.read(4 * n))
            self.offset = file.tell()
            self.data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
            self.width = w

    def ids(self, terms):
        return [self.index[t] for t in terms if t in self.index]

    @lru_cache(2048)
    def vector(self, i):
        start = self.offset + i * self.width
        v = [x for b in self.data[start : start + self.width] for x in NIBBLES[b]]
        scale = 1 / math.sqrt(dot(v, v))
        return tuple(x * scale for x in v)

    def pooled(self, terms, j=0):
        ids = self.ids(terms)
        if not ids:
            return (0.0,) * (self.width * 2)
        if len(ids) == 1:
            return self.vector(ids[0])
        r = list(map(sum, zip(*(self.vector(i) for i in ids))))
        mag = math.sqrt(dot(r, r)) or 1
        return tuple(v / mag for v in r)

    def choose(self, child, parents):
        if not 2 <= len(parents) <= 24 or any(
            t not in self.index for t in [child, *parents]
        ):
            return
        v = self.vector(self.index[child])
        options = sorted((dot(v, self.vector(self.index[p])), p) for p in parents)
        if options[-1][0] > options[-2][0]:
            return options[-1][1]

    def broader(self, left, right):
        if left not in self.index or right not in self.index:
            return
        a, b = self.breadth[self.index[left]], self.breadth[self.index[right]]
        if a != b:
            return left if a > b else right

    def scores(self, question, answers):
        v = self.pooled(split(question))
        return [dot(v, self.pooled(split(text))) for text in answers]


@lru_cache(1)
def tiny():
    return Folded(os.environ["PENLOGIC_FOLD"])


if __name__ == "__main__":
    build(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        sys.argv[3] if len(sys.argv) > 3 else "mixed256",
    )
