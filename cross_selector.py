"""Evolve one scoring heuristic per left-out domain. Only other domains supply fitness."""

import random, json, sys, math
from pathlib import Path
import numpy as np
from selector_eval import sets
from meta_icl import views


def data(data_path, folder, archive):
    feats = []
    votes = []
    truth = []
    names = []
    for name, groups in sets(data_path, folder, archive):
        names.append(name)
        rng = random.Random(465)
        for i in range(180):
            n = 2 + i % 3
            blocks = [rng.sample(g, n + 1) for g in rng.sample(groups, 3)]
            t = rng.randrange(3)
            rows = [x for block in blocks for x in block[:n]] + [blocks[t][-1]]
            context = list(views(rows, [c for c in range(3) for _ in range(n)], 3))
            feats.append([f for _, f, _ in context])
            votes.append([v for _, _, v in context])
            truth.append(t)
        print("prepared", name, flush=True)
    width = max(map(len, feats))
    X = np.zeros((len(truth), width, 10), dtype="f")
    V = np.zeros((len(truth), width, 3), dtype="f")
    mask = np.full(X.shape[:2], -1.0e4, dtype="f")
    for i, (f, v) in enumerate(zip(feats, votes)):
        if len(f):
            X[i, : len(f)] = f
            V[i, : len(v)] = v
            mask[i, : len(f)] = 0
    return X, V, mask, np.array(truth), names


def margins(x, v, mask, y, w):
    z = x @ w + mask
    prob = np.exp(z - z.max(1, keepdims=True))
    votes = (prob[:, :, None] * v).sum(1) / prob.sum(1, keepdims=True)
    good = votes[np.arange(len(y)), y].copy()
    votes[np.arange(len(y)), y] = -1.0e3
    return good - votes.max(1)


def train(data):
    x, v, mask, y = data
    rng = np.random.default_rng(8327)
    base = np.zeros(10, dtype="f")
    base[0] = 8

    def score(w):
        d = margins(x, v, mask, y, w)
        return (d > 0).mean() + 0.35 * np.tanh(1.3 * d).mean() - 0.00004 * float(w @ w)

    pool = [(score(base), base)]
    for scale in [3.0, 1.5, 0.6, 0.15]:
        for _ in range(60):
            w = pool[rng.integers(len(pool))][1].copy()
            w += rng.normal(size=len(w)) * scale
            pool.append((score(w), w))
            pool.sort(key=lambda r: r[0], reverse=True)
            del pool[6:]
    return pool[0][1]


def main(data_path, folder, archive):
    x, v, m, y, names = data(data_path, folder, archive)
    total = 0
    for i, name in enumerate(names):
        test = np.arange(len(y)) // 180 == i
        w = train(tuple(z[~test] for z in (x, v, m, y)))
        hits = int((margins(x[test], v[test], m[test], y[test], w) > 1.0e-6).sum())
        total += hits
        print("excluded", name, "hits", hits, "of", int(test.sum()), flush=True)
    print("total", total, "of", len(y), flush=True)
    w = train((x, v, m, y))
    (folder / "cross.json").write_text(json.dumps(dict(linear=w.tolist())))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
