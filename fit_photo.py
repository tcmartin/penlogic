"""Compress a linear classifier on the existing hand-coded Imagenette features."""

import numpy as np
from pathlib import Path
import sys


def fit(x, y):
    mean = x.mean(0)
    sd = x.std(0) + 1e-6
    z = (x - mean) / sd
    gram = z.T @ z
    gram.flat[:: len(gram) + 1] += 3000
    w = np.linalg.solve(gram, z.T @ np.eye(10, dtype="f")[y])
    scale = np.max(abs(w), axis=0) / 127
    return dict(
        mean=mean.astype("f2"),
        sd=sd.astype("f2"),
        w=np.round(w / scale).astype("i1"),
        scale=scale,
    )


def scores(x, m):
    return ((x - m["mean"]) / m["sd"]) @ m["w"].astype("f") * m["scale"]


if __name__ == "__main__":
    data = np.load(sys.argv[1])
    x = data["Xtr"].astype("f")
    y = data["ytr"]
    assert x.shape == (9469, 4744)
    hold, train = np.split(np.random.default_rng(41).permutation(len(y)), [1800])
    s = scores(x[hold], fit(x[train], y[train]))
    margin = np.sort(s)[:, -1] - np.sort(s)[:, -2]
    cutoff = np.quantile(margin, 0.8)
    print(
        "training holdout",
        float((s.argmax(1) == y[hold]).mean()),
        "margin",
        cutoff,
        flush=True,
    )
    model = fit(x, y)
    np.savez_compressed("photo.npz", **model, cutoff=cutoff)
    z = data["Xva"].astype("f")
    pred = scores(z, model)
    top = pred.argsort(1)
    hit = top[:, -1] == data["yva"]
    accepted = np.sort(pred)[:, -1] - np.sort(pred)[:, -2] >= cutoff
    print(
        "Validation",
        len(hit),
        "top1",
        hit.sum(),
        "top3",
        (top[:, -3:] == data["yva"][:, None]).any(1).sum(),
        "accepted",
        accepted.sum(),
        "correct among accepted",
        hit[accepted].sum(),
        "bytes",
        Path("photo.npz").stat().st_size,
    )
