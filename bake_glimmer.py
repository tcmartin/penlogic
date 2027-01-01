"""Compile local Glimmer weights into independent, quantized similarity metrics."""

import sys, re, json, pathlib, sqlite3, collections
import numpy as np
from glimmer_file import directory, read

path, dest = sys.argv[1:3]
tokens, T = directory(path)
print("tensors", len(T), "tokens", len(tokens), flush=True)
vocab = set(json.load(open("weights-neighbors.json")))
if len(sys.argv) > 3:
    with sqlite3.connect(
        pathlib.Path(sys.argv[3]).resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        counts = collections.Counter(
            w
            for (text,) in db.execute("select body from notes")
            for w in re.findall("[a-z]{3,}", text.lower())
        )
        vocab.update(w for w, n in counts.items() if n >= 2)
entries = {}
for prefix in ["", "Ġ"]:
    for i, t in enumerate(tokens):
        if t.startswith(prefix) and t[len(prefix) :] in vocab:
            entries[t[len(prefix) :]] = i
terms = sorted(entries, key=entries.get)
ids = np.array([entries[t] for t in terms])
print("lexicon", len(ids), flush=True)
layers = sorted(int(k.split(".")[1]) for k in T if k.endswith(".attn_k.weight"))


def norm(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1.0e-12)


metrics = []
for name in ["token_embd.weight", "output.weight"]:
    print(name, T[name], flush=True)
    # Partition random signed coordinates into buckets, preserving inner products in expectation.
    rng = np.random.default_rng(9542)
    width = T[name][0][0]
    order = rng.permutation(width)
    signs = rng.choice([-1.0, 1.0], size=width).astype("f")
    mats = []
    if name.startswith("token"):
        for j in [0, len(layers) // 2, -1]:
            key = "blk.%d.attn_k.weight" % layers[j]
            m = norm(read(path, T[key]))
            print(key, m.shape, "rms", float(np.mean(m * m) ** 0.5), flush=True)
            mats.append(m)
    gather = [[] for _ in range(1 + len(mats))]
    for i in range(0, len(ids), 256):
        x = read(path, T[name], ids[i : i + 256])
        if not i:
            print(
                "raw example",
                terms[0],
                x[0, :6],
                float(np.linalg.norm(x[0])),
                flush=True,
            )
        gather[0].append((x[:, order] * signs).reshape(len(x), -1, 512).sum(1))
        for buf, m in zip(gather[1:], mats):
            buf.append(x @ m.T)
    for buf in gather:
        y = np.concatenate(buf)
        y = norm(y - y.mean(0))
        if not np.isfinite(y).all():
            raise ArithmeticError
        metrics.append(np.rint(np.clip(y * 500, -127, 127)).astype("i1"))
    print("done", name, flush=True)
out = pathlib.Path(dest)
out.mkdir(exist_ok=False)
(out / "terms.json").write_text(json.dumps(terms))
for j, x in enumerate(metrics):
    print(j, x.shape, flush=True)
    x.tofile(out / str(j))
