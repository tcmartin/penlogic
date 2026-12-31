"""Repeat the word -> operation experiment (embed_prior.py) on GGUF models:
Qwen4-35B-A3B and Muse Glimmer 1.5 30B, for both the input embedding
(token_embd.weight) and the output matrix (output.weight).

Only the rows we need are dequantized, plus a fixed random sample of 20,000
rows to estimate the mean direction that every token shares (subtracted
before taking cosines). Tokens are found by greedy longest match of
"Ġ" + word against the model's byte-level BPE vocabulary.

usage: python embed_gguf.py build MODEL.gguf MATRIX TAG
       python embed_gguf.py eval TAG
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import embed_prior  # noqa: E402
import prior  # noqa: E402
import tasks  # noqa: E402


def load(path, matrix):
    import gguf
    r = gguf.GGUFReader(path)
    f = r.fields["tokenizer.ggml.tokens"]
    vocab = [bytes(f.parts[i]).decode("utf-8", "replace") for i in f.data]
    t = [t for t in r.tensors if t.name == matrix][0]
    return vocab, t, gguf


def rows(t, gguf, ids):
    ids = np.asarray(sorted(set(ids)))
    out = gguf.quants.dequantize(np.asarray(t.data[ids]), t.tensor_type)
    return {int(i): out[k].astype(np.float32) for k, i in enumerate(ids)}


def segment(text, index, maxlen):
    """Greedy longest-match tokenization of a string against the vocab."""
    ids, i = [], 0
    while i < len(text):
        for L in range(min(maxlen, len(text) - i), 0, -1):
            j = index.get(text[i:i + L])
            if j is not None:
                ids.append(j)
                i += L
                break
        else:
            i += 1
    return ids


def build(path, matrix, tag):
    vocab, t, gguf = load(path, matrix)
    index = {}
    for k, s in enumerate(vocab):
        index.setdefault(s, k)
    maxlen = max(len(s) for s in vocab[:200000])
    words = set()
    for _, text, name, _ in prior.corpus(include_dev=True):
        words |= prior.words(text, name)
    for tk in tasks.load("humaneval") + tasks.load("mbpp"):
        words |= prior.words(tk.description, tk.name)
    words = sorted(words)
    sp = embed_prior.spellings()
    ops = sorted(sp)
    seg = {w: segment("Ġ" + w, index, maxlen) for w in words}
    oseg = {o: [segment("Ġ" + s, index, maxlen) for s in sorted(sp[o])] for o in ops}
    need = {i for v in seg.values() for i in v} | {i for v in oseg.values() for s in v for i in s}
    rng = np.random.default_rng(0)
    sample = rng.choice(len(vocab), size=20000, replace=False)
    R = rows(t, gguf, list(need) + list(sample))
    mu = np.mean([R[int(i)] for i in sample], axis=0)

    def vec(ids):
        v = np.mean([R[i] for i in ids], axis=0) - mu
        return v / (np.linalg.norm(v) + 1e-8)
    W = np.stack([vec(seg[w]) for w in words])
    O = np.stack([np.mean([vec(s) for s in oseg[o] if s], axis=0) for o in ops])
    O = O / np.linalg.norm(O, axis=1, keepdims=True)
    S = W @ O.T
    S = (S - S.mean(0, keepdims=True)) / (S.std(0, keepdims=True) + 1e-8)
    table = {w: [round(float(x), 2) for x in S[i]] for i, w in enumerate(words)}
    json.dump({"ops": ops, "table": table, "model": os.path.basename(path), "matrix": matrix},
              open(os.path.join(HERE, "data", f"embed_prior-{tag}.json"), "w"))
    print(tag, "words", len(words), "ops", len(ops), "rows dequantized", len(R))
    show(table, ops)


PROBES = ["vowel", "uppercase", "reverse", "remainder", "largest", "duplicate", "palindrome", "square",
          "average", "binary", "lowercase", "smallest", "count", "sort", "even"]


def show(table, ops):
    for w in PROBES:
        if w in table:
            row = table[w]
            top = sorted(range(len(ops)), key=lambda k: -row[k])[:4]
            print(f"  {w:12s} -> " + ", ".join(f"{ops[k]} {row[k]:.1f}" for k in top))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        import shutil
        tag = sys.argv[2]
        src = os.path.join(HERE, "data", f"embed_prior-{tag}.json")
        # embed_prior.evaluate reads data/embed_prior.json; point it at this table
        orig = os.path.join(HERE, "data", "embed_prior.json")
        backup = orig + ".q35"
        if not os.path.exists(backup):
            shutil.copy(orig, backup)
        shutil.copy(src, orig)
        try:
            print(tag)
            embed_prior.evaluate()
        finally:
            shutil.copy(backup, orig)
