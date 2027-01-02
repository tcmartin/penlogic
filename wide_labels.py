"""Re-fit the five-way learner with the two wide views, keeping the original episode split."""

from episode_fit import groups, episodes
from weight_space import ROOT, Space, WIDTHS
import sys, json
import numpy as np


def gram(rows, s, j):
    w = (*WIDTHS, 6656, 6656)[j]
    table = (
        np.frombuffer(s.maps[j], dtype="i1").reshape(-1, w)
        if j < 5
        else np.memmap(
            ROOT / "wide" / str(j - 5), dtype="i1", mode="r", shape=(len(s.index), w)
        )
    )
    out = []
    for i in range(0, len(rows), 20):
        x = table[rows[i : i + 20]].astype("f")
        x /= np.maximum(np.linalg.norm(x, axis=2, keepdims=True), 1.0e-8)
        out.append(x @ x[:, :10].transpose(0, 2, 1))
    return np.concatenate(out)


def predict(k):
    return k[:, 10:] @ np.linalg.solve(
        k[:, :10] + 0.15 * np.eye(10),
        np.broadcast_to(np.eye(5).repeat(2, axis=0), (len(k), 10, 5)),
    )


def fit(k):
    f = np.stack([predict(m[:250]) for m in k], axis=-1)
    x = (f - f.mean(2, keepdims=True)).reshape(-1, len(k))
    y = np.tile(np.eye(5).repeat(3, axis=0) - 0.2, (250, 1)).ravel()
    w = np.maximum(0, np.linalg.solve(x.T @ x + np.eye(len(k)), x.T @ y))
    return 2 * w / w.sum()


def hits(k, w):
    return predict(np.einsum("i,ijkl->jkl", w, k[:, 250:])).argmax(2) == np.arange(
        5
    ).repeat(3)


def main(path):
    s = Space(ROOT)
    g = groups(path, s)
    sets = list(episodes(g[::2], 250, 317)) + list(episodes(g[1::2], 400, 782))
    rows = np.array([np.r_[a, b] for a, b in sets])
    k = np.stack([gram(rows, s, j) for j in range(7)])
    old = hits(k[:5], np.asarray(s.kernel))
    w = fit(k)
    new = hits(k, w)
    print("kernel", w)
    print(
        "old",
        old.sum(),
        "new",
        new.sum(),
        "wide only",
        hits(k[5:], fit(k[5:])).sum(),
        "of",
        old.size,
    )
    print("gains", (~old & new).sum(), "losses", (old & ~new).sum())
    assert old.sum() == 4001
    (ROOT / "wide" / "label-kernel.json").write_text(json.dumps(w.tolist()))


if __name__ == "__main__":
    main(sys.argv[1])
