"""Read-only word representations learned directly from prose. No GGUF or Python packages."""

from pathlib import Path
from functools import lru_cache
import math, mmap, struct, os, re, json

N = 32768


class Book:
    def __init__(self, path):
        with open(path, "rb") as f:
            self.data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        magic, size, self.k, self.tokens = struct.unpack_from("<4sIIQ", self.data)
        if magic != b"PLR1" or self.k != 80:
            raise ValueError("bad book")
        self.words = [""] + self.data[20 : 20 + size].decode().splitlines()
        self.index = {w: i for i, w in enumerate(self.words) if w}
        self.freq = struct.unpack_from("<32768I", self.data, 20 + size)
        self.start = 20 + size + 4 * N
        p = self.start + 3 * N * self.k * 4
        self.modes = []
        for _ in range(2):
            n = struct.unpack_from("<I", self.data, p)[0]
            self.modes.append((p + 4, n))
            p += 4 + n * 8
        if p != len(self.data):
            raise ValueError("bad book length")
        self.prior = max(range(len(self.words)), key=self.freq.__getitem__)

    @lru_cache(4096)
    def row(self, i, view):
        if not i:
            return {}
        pos = self.start + (N * view + i) * self.k * 4
        return {
            v >> 16: math.expm1((v & 65535) / 2048)
            for v in struct.unpack_from("<80I", self.data, pos)
            if v
        }

    @lru_cache(12000)
    def vector(self, i, view):
        if not i:
            return {}
        weights = {}
        for j, c in self.row(i, view).items():
            expected = (
                (6 if view == 2 else 1) * self.freq[i] * self.freq[j] / self.tokens
            )
            # Center relative to chance. Give rare single occurrences less influence.
            weights[j] = math.sqrt(c) * math.log1p(c / (expected + 0.25))
        norm = math.sqrt(sum(x * x for x in weights.values())) or 1
        return {k: v / norm for k, v in weights.items()}

    def cues(self, i, j):
        if not i or not j:
            return (0.0,) * 4
        f = []
        for v in range(3):
            a, b = self.vector(i, v), self.vector(j, v)
            if len(a) > len(b):
                a, b = b, a
            f.append(sum(val * b.get(k, 0.0) for k, val in a.items()))
        f.append(self.vector(i, 2).get(j, 0) + self.vector(j, 2).get(i, 0))
        return tuple(f)

    def frame(self, a, b, gap):
        pos, hi = self.modes[gap]
        lo = 0
        target = a * N + b
        while lo < hi:
            m = (lo + hi) // 2
            key, w, n = struct.unpack_from("<IHH", self.data, pos + m * 8)
            if key == target:
                return w, n
            if key < target:
                lo = m + 1
            else:
                hi = m
        return 0, 0
