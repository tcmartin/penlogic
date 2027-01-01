"""Cross-fitted correlation memory. Learn which cues predict each answer relative to its alternatives."""

import numpy as np
from fit_space import fit, data
from weight_space import ROOT, Space, WIDTHS
import sys


def encode(examples, space=None):
    space = space or Space(ROOT)
    table = (
        np.frombuffer(space.maps[4], dtype="i1").reshape(-1, WIDTHS[4]).astype("f")
        / 500
    )

    def pool(seq):
        rows = space.ids(seq)
        if not rows:
            return np.zeros(512, dtype="f")
        v = table[rows].sum(0)
        return v / max(1e-7, np.linalg.norm(v))

    q = np.stack([pool(x) for x, *_ in examples])
    a = np.stack([[pool(y) for y in answers] for _, answers, *_ in examples])
    return q, a


def learn(q, a, y, mask):
    contrast = a[mask] - a[mask].mean(1, keepdims=True)
    return q[mask].T @ contrast[np.arange(len(contrast)), y[mask]]


def recall(q, a, m):
    return np.einsum("ij,ikj->ik", q @ m, a)


def extend(x, q, a, y, mask):
    z = np.zeros_like(x[:, :, 0])
    bins = np.arange(len(x)) % 4
    for i in range(4):
        chosen = mask & (bins == i)
        z[chosen] = recall(q[chosen], a[chosen], learn(q, a, y, mask & ~chosen)) * 4 / 3
    m = learn(q, a, y, mask)
    z[~mask] = recall(q[~mask], a[~mask], m)
    return np.dstack([x, z]), m


def load():
    f = np.load(ROOT / "features.npz")
    return f["X"], f["Y"], f["part"]


if __name__ == "__main__":
    x, y, p = load()
    q, a = encode(list(data(sys.argv[1])))
    np.savez(ROOT / "pooled.npz", q=q, a=a)
    mask = p >= 2
    val = p == 1
    z, m = extend(x, q, a, y, mask)
    for t in [x, z, z[:, :, -1:]]:
        w = fit(t[mask], y[mask])
        print(
            t.shape, (np.argmax(t[val] @ w, axis=1) == y[val]).sum(), w[-1], flush=True
        )
