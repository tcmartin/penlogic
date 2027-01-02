"""Local, read-only random access to original GGUF tensor rows. No model runtime needed."""

import json, os, sys, time, random
from pathlib import Path


def signature(stat):
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]


def build(path, dest):
    from glimmer_file import directory, gguf

    source = path.resolve()
    identity = signature(source.stat())
    tokens, t = directory(source)
    index = {}
    for name, (shape, kind, start) in t.items():
        block, size = gguf.GGML_QUANT_SIZES[kind]
        width = shape[0]
        if width % block:
            raise ValueError(name)
        rows = 1
        for count in shape[1:]:
            rows *= count
        stride = width // block * size
        if start + stride * rows > identity[2]:
            raise ValueError(name)
        index[name] = [start, stride, rows, shape, int(kind)]
    if identity != signature(source.stat()):
        raise RuntimeError("Checkpoint changed during indexing")
    with dest.open("x") as f:
        json.dump(
            dict(file=str(source), identity=identity, tensors=index),
            f,
            separators=(",", ":"),
        )
    print("indexed", len(index), "tensors", "bytes", dest.stat().st_size, flush=True)


class Shelf:
    def __init__(self, path):
        meta = json.loads(Path(path).read_text())
        self.tensors = meta["tensors"]
        self.identity = meta["identity"]
        self.file = open(meta["file"], "rb", buffering=0)
        if signature(os.fstat(self.file.fileno())) != self.identity:
            self.close()
            raise ValueError("Source changed. Rebuild this index.")

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def read(self, name, row, count=1):
        start, stride, n, shape, kind = self.tensors[name]
        if not 0 <= row < row + count <= n:
            raise IndexError(row)
        if signature(os.fstat(self.file.fileno())) != self.identity:
            raise ValueError("Source changed")
        data = os.pread(self.file.fileno(), stride * count, start + row * stride)
        if len(data) != stride * count:
            raise IOError("Incomplete tensor row")
        return data


def audit(path):
    start = time.perf_counter_ns()
    with Shelf(path) as s:
        print("index open ms", (time.perf_counter_ns() - start) / 1.0e6, flush=True)
        rng = random.Random(63)
        checks = []
        times = []
        for name, (off, stride, n, shape, kind) in s.tensors.items():
            row = rng.randrange(n)
            t = time.perf_counter_ns()
            data = s.read(name, row)
            times.append((time.perf_counter_ns() - t) / 1.0e3)
            checks.append((name, row, data))
        for label in ["first pass", "immediate replay"]:
            times.sort()
            print(
                label,
                "p50,p95,max us",
                *[
                    round(times[i], 2)
                    for i in (len(times) // 2, int(0.95 * len(times)), -1)
                ],
                flush=True
            )
            times = []
            for name, row, data in checks:
                t = time.perf_counter_ns()
                block = s.read(name, row)
                times.append((time.perf_counter_ns() - t) / 1.0e3)
                assert block == data
        # Validate against an independent GGUF parser after timing.
        import gguf

        r = gguf.GGUFReader(s.file.name)
        original = {x.name: x for x in r.tensors}
        assert len(original) == len(checks)
        for name, row, data in checks:
            ref = original[name]
            assert ref.data_offset == s.tensors[name][0]
            assert ref.n_bytes == s.tensors[name][1] * s.tensors[name][2]
            assert ref.data.reshape(s.tensors[name][2], -1)[row].tobytes() == data
        print("matched", len(checks), "sampled rows", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "audit":
        audit(sys.argv[2])
