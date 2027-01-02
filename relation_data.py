"""Extract first-sense noun pairs. Keep both words on the same side of a vocabulary split."""

from collections import defaultdict, Counter
import hashlib, zipfile, random, sys
from pathlib import Path
from weight_space import ROOT, Space, split


def pairs(path, space):
    assert (
        hashlib.sha256(Path(path).read_bytes()).hexdigest()
        == "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59"
    )
    nodes = defaultdict(list)
    with zipfile.ZipFile(path) as db:
        for line in db.open("wordnet/index.noun"):
            if line.startswith(b" "):
                continue
            f = line.split()
            term = f[0].decode()
            if term in space.index and split(term):
                nodes[f[6 + int(f[3])]].append(term)
        edges = defaultdict(list)
        for line in db.open("wordnet/data.noun"):
            if line.startswith(b" "):
                continue
            f = line.split(b"|")[0].split()
            if f[0] not in nodes:
                continue
            for j in range(5 + 2 * int(f[3], 16), len(f), 4):
                if f[j] in (b"@", b"#p", b"#m", b"#s"):
                    edges[f[0]].append((f[j], f[j + 1]))
    groups = defaultdict(list)
    for node, words in nodes.items():
        for a in words:
            for b in words:
                if a < b:
                    yield "same", a, b
        for k, target in edges[node]:
            if k == b"@":
                groups[target].append(words)
            if target in nodes:
                for a in words:
                    for b in nodes[target]:
                        yield "kind" if k == b"@" else "part", a, b
    for children in groups.values():
        for i, group in enumerate(children):
            for other in children[:i]:
                for a in group:
                    for b in other:
                        yield "peer", min(a, b), max(a, b)


def partition(path, space):
    # Split by word, before picking distractors. Drop ambiguous pairs.
    seen = defaultdict(set)
    for k, a, b in pairs(path, space):
        seen[tuple(sorted((a, b)))].add((k, a, b))

    def side(w):
        v = hashlib.sha256(("rel-v1 " + w).encode()).digest()[0]
        return 0 if v < 128 else 1 if v < 179 else 2

    out = [defaultdict(list) for _ in range(3)]
    for key, options in sorted(seen.items()):
        if len(options) != 1:
            continue
        k, a, b = next(iter(options))
        if side(a) == side(b):
            out[side(a)][k].append((a, b))
    return out


if __name__ == "__main__":
    for g in partition(sys.argv[1], Space(ROOT)):
        print({k: len(v) for k, v in g.items()})
