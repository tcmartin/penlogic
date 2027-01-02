"""Search for a metric using noun demonstrations only. No development labels in the fit."""

from fit_wide import layout
from fold_eval import unpack
from edge_pack import collect
from weight_space import ROOT, Space
import numpy as np
import json, sys
from pathlib import Path


def main(edge, codes, wordnet, dest, k):
    adj = collect(edge)[:, :k]
    x = unpack(np.fromfile(codes, dtype="u1").reshape(len(adj), -1))
    s = Space(ROOT)
    sets = layout(wordnet, s)

    def features(rows):
        a, b = rows[:, 0], rows[:, 1:]
        cos = np.einsum("ij,ikj->ik", x[a], x[b])
        # Share the same sparse graph for directional ranks and neighborhood overlap.
        f = np.zeros((len(rows), 5, 5))
        f[:, :, 0] = cos
        lookup = [
            {v: 1 / (r + 1) ** 0.5 for r, v in enumerate(row)} for row in adj.tolist()
        ]
        for i, u in enumerate(a):
            left = lookup[u]
            for j, v in enumerate(b[i]):
                right = lookup[v]
                f[i, j, 1:] = [
                    left.get(v, 0),
                    right.get(u, 0),
                    len(left.keys() & right.keys()) ** 0.5,
                    sum(w * right.get(key, 0) for key, w in left.items()),
                ]
        return f

    train = features(sets[0])

    def hits(f, w):
        z = f @ w
        return int((z[:, 0] > z[:, 1:].max(1)).sum())

    w = np.array([1.0, 0.1, 0.1, 0.02, 0.02])
    rng = np.random.default_rng(7197)
    for scale in [0.15, 0.06, 0.02, 0.005]:
        for _ in range(100):
            trial = w.copy()
            trial[1:] = np.maximum(0, w[1:] + scale * rng.normal(size=4))
            if hits(train, trial) > hits(train, w):
                w = trial
    print("weights", w, "train", hits(train, w), len(train))
    dest.write_text(json.dumps(w.tolist()))
    print("dev", [hits(features(t), w) for t in sets[1:]])


if __name__ == "__main__":
    main(
        Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), int(sys.argv[5])
    )
