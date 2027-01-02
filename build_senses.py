"""Learn a scoring rule on usage examples. Only definitions and five coefficients ship."""

import zipfile, sys, re, random, struct, json, zlib
from pathlib import Path
import numpy as np
from sense_memory import features, fingerprint
from folded_space import Folded


def dictionary(z, model):
    meanings = {w: [] for w in model.index}
    for pos in ["noun", "verb", "adj", "adv"]:
        ids = {}
        for line in z.open("wordnet/index." + pos):
            if line.startswith(b" "):
                continue
            f = line.decode().split()
            if f[0] in meanings:
                ids[f[0]] = f[6 + int(f[3]) :]
        nodes = {}
        for line in z.open("wordnet/data." + pos):
            if line.startswith(b" "):
                continue
            key = line[:8].decode()
            raw = line.split(b"|", 1)[1].decode().strip()
            gloss = raw.split('"')[0].strip(" ;")
            if gloss:
                nodes[key] = (gloss, re.findall('"([^"]+)"', raw))
        for w, keys in ids.items():
            meanings[w].extend(nodes[k] for k in keys if k in nodes)
    return meanings


def main(model, z, dest):
    d = dictionary(z, model)
    words = [
        w
        for w, g in d.items()
        if 2 <= len(g) <= 12 and sum(bool(ex) for _, ex in g) >= 2
    ]
    random.Random(38453).shuffle(words)

    def cases(words):
        out = []
        for w in words:
            g = d[w]
            for i, (_, examples) in enumerate(g):
                if examples:
                    rows = [
                        features(model, w, examples[0], s, j)
                        for j, (s, _) in enumerate(g)
                    ]
                    out.append((rows, i))
        print("words", len(words), "examples", len(out), flush=True)
        x = np.full((len(out), 12, 5), -1e4)
        for k, (rows, _) in enumerate(out):
            x[k, : len(rows)] = rows
        return x, np.array([i for _, i in out])

    x, y = cases(words[:600])

    def count(x, y, w):
        return int(((x @ w).argmax(1) == y).sum())

    rng = np.random.default_rng(54)
    w = np.array([0.1, 0.2, 1.0, 0.5, 0.2])
    for scale in [0.6, 0.25, 0.1, 0.04, 0.01]:
        for delta in rng.normal(size=(50, 5)) * scale:
            trial = np.clip(w + delta, 0.0001, 3.0)
            if count(x, y, trial) > count(x, y, w):
                w = trial
    print("fit", count(x, y, w), w, flush=True)
    data = bytearray()
    offsets = [0]
    rows = [[s for s, _ in g] for g in d.values()]
    for i in range(0, len(rows), 64):
        data.extend(zlib.compress(json.dumps(rows[i : i + 64]).encode(), 9))
        offsets.append(len(data))
    meta = json.dumps(
        dict(vocab=fingerprint(model), weights=w.tolist(), offsets=offsets)
    ).encode()
    dest.write_bytes(struct.pack("<I", len(meta)) + meta + data)
    dest.with_name("WordNet-LICENSE").write_bytes(z.read("wordnet/LICENSE"))
    print(
        "definitions",
        sum(map(len, rows)),
        "terms",
        sum(map(bool, rows)),
        "bytes",
        dest.stat().st_size,
        flush=True,
    )
    x, y = cases(words[600:1000])
    print(
        "test first, overlap, learned, total",
        count(x, y, [1, 0, 0, 0, 0]),
        count(x, y, [0.001, 1, 0, 0, 0]),
        count(x, y, w),
        len(y),
    )


if __name__ == "__main__":
    main(Folded(sys.argv[1]), zipfile.ZipFile(sys.argv[2]), Path(sys.argv[3]))
