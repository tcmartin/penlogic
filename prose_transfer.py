"""Use raw-text cues on existing five-way, two-example WordNet development episodes."""

from pathlib import Path
import numpy as np
from prose import Book
from episode_fit import groups, episodes
from weight_space import ROOT, Space
from fold_eval import unpack
import sys, json


def main(path, archive, codes):
    book = Book(path)
    space = Space(ROOT)
    g = groups(archive, space)
    rows = np.stack(
        [
            np.r_[a, b]
            for a, b in list(episodes(g[::2], 250, 317))
            + list(episodes(g[1::2], 400, 782))
        ]
    )
    ids = np.array([book.index.get(t, 0) for t in space.index])[rows]
    print("known word slots", int((ids > 0).sum()), "of", ids.size, flush=True)
    f = np.array(
        [[[book.cues(int(a), int(b)) for b in r[:10]] for a in r[10:]] for r in ids]
    )
    x = unpack(np.fromfile(codes, dtype="u1").reshape(len(space.index), -1))
    baseline = x[rows[:, 10:]] @ x[rows[:, :10]].transpose(0, 2, 1)
    z = (
        np.concatenate([f, baseline[:, :, :, None]], axis=3)
        .reshape(-1, 15, 5, 2, 5)
        .mean(3)
    )
    target = np.tile(np.eye(5).repeat(3, axis=0) - 0.2, (250, 1))
    result = {}
    for label, mat in [
        ("fold", z[:, :, :, 4:]),
        ("reading", z[:, :, :, :4]),
        ("combined", z),
    ]:
        mat = mat - mat.mean(2, keepdims=True)
        train = mat[:250].reshape(-1, mat.shape[-1])
        w = np.linalg.solve(
            train.T @ train + np.eye(train.shape[1]), train.T @ target.ravel()
        )
        pred = mat[250:] @ w
        hits = (pred.argmax(2) == np.arange(5).repeat(3)) & (
            (pred == pred.max(2, keepdims=True)).sum(2) == 1
        )
        print(
            label,
            "correct",
            int(hits.sum()),
            "of",
            hits.size,
            "weights",
            w.tolist(),
            flush=True,
        )
        result[label] = w.tolist()
    path.with_suffix(".metric").write_text(json.dumps(result))


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:])
