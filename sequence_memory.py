"""Independent learned sequence tables, opened read-only and only on demand."""

import mmap, struct, re, os
from pathlib import Path
from functools import lru_cache


class Sequence:
    def __init__(self, path):
        with open(path, "rb") as f:
            if f.read(4) != b"PLS1":
                raise ValueError("unknown table")
            n = struct.unpack("<H", f.read(2))[0]
            if not 1 < n <= 256:
                raise ValueError
            self.labels = [
                f.read(struct.unpack("<H", f.read(2))[0]).decode() for _ in range(n)
            ]
            self.count = struct.unpack("<I", f.read(4))[0]
            self.base = f.tell()
            self.values = self.base + 12 * (self.count + 1)
            self.buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            if self.values > len(self.buf) or self.values + 4 * struct.unpack_from(
                "<I", self.buf, self.values - 4
            )[0] != len(self.buf):
                raise ValueError("truncated table")
        self.lookup = lru_cache(32768)(self._lookup)

    def _lookup(self, key):
        lo, hi = 0, self.count
        while lo < hi:
            m = (lo + hi) // 2
            k, start = struct.unpack_from("<QI", self.buf, self.base + 12 * m)
            if k == key:
                end = struct.unpack_from("<I", self.buf, self.base + 12 * m + 20)[0]
                if not start <= end or self.values + 4 * end > len(self.buf):
                    raise ValueError
                return tuple(
                    struct.iter_unpack(
                        "<Hh", self.buf[self.values + 4 * start : self.values + 4 * end]
                    )
                )
            if k < key:
                lo = m + 1
            else:
                hi = m
        return ()

    def predict(self, text, local=False, single_stress=False):
        x = b"^" + text.encode("ascii") + b"$"
        if not 3 <= len(x) <= 66 or b"^" in x[1:-1] or b"$" in x[1:-1]:
            raise ValueError
        chunks = []
        options = []
        for i in range(1, len(x) - 1):
            scores = {}
            radius = 0 if local else 4
            for left in range(min(radius, i) + 1):
                key = left + 1
                for j in range(i - left, min(i + radius + 1, i - left + 6, len(x))):
                    key = (key << 8) | x[j]
                    if j >= i:
                        for k, v in self.lookup(key):
                            scores[k] = scores.get(k, 0) + v
            if not scores:
                continue
            best = max(scores, key=scores.get)
            chunks.append(best if scores[best] > 0 else 0)
            if single_stress:
                options.append(scores)

        def emit(keys):
            return [self.labels[t] for key in keys for t in divmod(key, 256) if t]

        raw = emit(chunks)
        if not single_stress or sum(t.endswith("1") for t in raw) == 1:
            return raw
        # The two best partial paths have either zero or one primary stress.
        paths = {0: (0, [])}
        for scores in options:
            paths2 = {}
            for key, v in scores.items():
                n = sum(t.endswith("1") for t in emit([key]))
                for seen, (val, seq) in paths.items():
                    if seen + n <= 1 and (
                        seen + n not in paths2 or val + v > paths2[seen + n][0]
                    ):
                        paths2[seen + n] = (val + v, seq + [key])
            paths = paths2
        return emit(paths[1][1]) if 1 in paths else raw


@lru_cache(4)
def load(path):
    return Sequence(path)


def handle(text):
    root = Path(
        os.getenv(
            "PENLOGIC_SKILLS", Path(__file__).resolve().parent.parent / "learner-v1"
        )
    )
    cmd = re.fullmatch(r"/sequence ([a-z0-9_-]{1,40}) ([^\s^$]{1,64})", text)
    if cmd:
        try:
            return (
                " ".join(load(root / (cmd[1] + ".pls")).predict(cmd[2]))
                or "No prediction."
            )
        except (OSError, ValueError, IndexError, struct.error):
            return "Unknown sequence skill or unsupported input."
    m = re.fullmatch(
        r"(?i)(?:/say |pronounce |how (?:do (?:i|you)|to) pronounce )([a-z]{1,64})[?.]?",
        text,
    )
    if m:
        path = Path(
            os.environ.get(
                "PENLOGIC_SEQUENCE",
                root / "speech.pls",
            )
        )
        try:
            result = load(path).predict(m[1].lower(), single_stress=True)
            if result:
                return "Predicted pronunciation (ARPAbet) — " + " ".join(result)
        except (OSError, ValueError, IndexError, struct.error):
            pass
        return "I need a local pronunciation table for that."
