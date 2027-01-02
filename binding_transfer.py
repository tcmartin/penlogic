"""Test whether Q/K identity matching generalizes to novel members of learned categories."""

import sys, json
from pathlib import Path
import numpy as np
from episode_fit import groups, episodes
from inspect_binding import project, unit
from tensor_shelf import Shelf
from fold_eval import unpack
from weight_space import ROOT, Space


def main(folder, index, wordnet, codes):
    space = Space(ROOT)
    g = groups(wordnet, space)
    cases = list(episodes(g[::2], 250, 317)) + list(episodes(g[1::2], 400, 782))
    ids, rows = np.unique(
        np.stack([np.r_[a, b] for a, b in cases]), return_inverse=True
    )
    rows = rows.reshape(-1, 25)
    x = unit(
        np.memmap(ROOT / "wide/0", dtype="i1", mode="r")
        .reshape(-1, 6656)[ids]
        .astype("f")
    )
    small = unpack(np.fromfile(codes, dtype="u1").reshape(-1, 128)[ids])

    def feature(u, v):
        q, k = u[rows[:, 10:]], v[rows[:, :10]]
        return (q @ k.transpose(0, 2, 1)).reshape(len(rows), 15, 5, 2).mean(3)

    features = [feature(small, small)]
    scores = json.loads((folder / "screen.json").read_text())
    with Shelf(index) as s:
        for _, layer, h in scores[:6]:
            q, a = project(s, layer, "q", [h], list(range(128)))
            k, b = project(s, layer, "k", [h // 16], list(range(128)))
            u = unit(unit(x @ q[0].T) * a)
            v = unit(unit(x @ k[0].T) * b)
            features.extend([feature(u, v), feature(u, u), feature(v, v)])
    z = np.stack(features, axis=-1)
    z -= z.mean(2, keepdims=True)
    target = np.tile(np.eye(5).repeat(3, axis=0) - 0.2, (250, 1))

    def fit(z):
        a = z[:250].reshape(-1, z.shape[-1])
        return np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ target.ravel())

    for label, v in [("fold", z[:, :, :, :1]), ("qk", z[:, :, :, 1:]), ("joint", z)]:
        w = fit(v)
        pred = (v[250:] @ w).argmax(2)
        print(
            label,
            "correct",
            int((pred == np.arange(5).repeat(3)).sum()),
            "of",
            pred.size,
            flush=True,
        )
        (folder / (label + ".json")).write_text(json.dumps(w.tolist()))


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:])
