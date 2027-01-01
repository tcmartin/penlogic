"""Fit pairwise ridge weights from SciQ training only. No supporting text is passed to the classifier."""

import numpy as np
import hashlib, sys, random, json
import pyarrow.parquet as pq
from weight_space import ROOT, WIDTHS, Space, split, stats, lexical, words
from pathlib import Path


def data(path):
    rng = random.Random(9827)
    seen = set()
    for r in pq.read_table(path).to_pylist():
        q = r["question"]
        if not r["support"].strip() or q in seen:
            continue
        seen.add(q)
        key = hashlib.sha256(" ".join(words(r["support"])).encode()).hexdigest()
        a = [r["correct_answer"]] + [r["distractor" + str(i)] for i in (1, 2, 3)]
        if len(set(a)) != 4:
            continue
        rng.shuffle(a)
        yield split(q), [split(x) for x in a], a.index(r["correct_answer"]), int(
            key[:8], 16
        ) % 5


def features(space, examples):
    tables = [
        np.frombuffer(x, dtype=np.int8).reshape(-1, w).astype("f")
        for x, w in zip(space.maps, WIDTHS)
    ]
    for q, options, _, _ in examples:
        x = space.ids(q)
        r = []
        for a in options:
            y = space.ids(a)
            f = lexical(q, a) + [len(y), len(y) / max(1, len(a))]
            for m in tables:
                f.extend(stats((m[x] @ m[y].T / 250000).tolist() if x and y else []))
            r.append(f)
        yield r


def fit(x, y):
    X = x - x.mean(axis=1, keepdims=True)
    X = X.reshape(-1, x.shape[2])
    z = (np.eye(4)[y] - 0.25).ravel()
    gram = X.T @ X
    return np.linalg.solve(
        gram + np.diag(np.maximum(np.diag(gram) * 0.03, 0.001)), X.T @ z
    )


def main(path):
    examples = list(data(path))
    print("examples", len(examples), flush=True)
    s = Space(ROOT)
    X = np.array(list(features(s, examples)))
    for k in (0, 11, 101):
        q, a, *_ = examples[k]
        assert np.allclose(X[k], np.array([s.features(q, t) for t in a]), atol=1e-6)
    Y = np.array([r[2] for r in examples])
    part = np.array([r[3] for r in examples])
    np.savez(ROOT / "features.npz", X=X, Y=Y, part=part)
    report(X, Y, part)


def report(X, Y, part):
    train = part >= 2
    val = part == 1
    print("fit", train.sum(), "validation", val.sum(), "reserved", (part == 0).sum())
    for name, cols in [
        ("lexical", list(range(6))),
        ("coverage", list(range(8))),
        ("input", list(range(14))),
        ("keys", list(range(8)) + list(range(14, 32))),
        ("output", list(range(8)) + list(range(32, 38))),
        ("inout", list(range(14)) + list(range(32, 38))),
        ("all", list(range(38))),
    ]:
        f = X[:, :, cols]
        w = fit(f[train], Y[train])
        print(name, (np.argmax(f[val] @ w, axis=1) == Y[val]).sum(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
