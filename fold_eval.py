"""Compare tiny codes, no evaluation labels go into the compressor."""

import numpy as np
import sys, time, json
from pathlib import Path
from weight_space import ROOT, Space
from fit_wide import layout
from episode_fit import groups, episodes
from wide_labels import predict


def pack(x):
    x = x - x.mean(0)
    x /= np.maximum(1e-10, np.linalg.norm(x, axis=1, keepdims=True))
    q = np.clip(np.floor(x * (2.7 * np.sqrt(x.shape[1])) + 8), 0, 15).astype("u1")
    return q[:, ::2] | (q[:, 1::2] << 4)


def unpack(code):
    x = (
        np.stack([code & 15, code >> 4], axis=-1).reshape(len(code), -1).astype("f")
        - 7.5
    )
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def whiten(x, n):
    x = x - x.mean(0)
    e, v = np.linalg.eigh(x.T @ x)
    return (x @ v[:, -n:]) / np.maximum(e[-n:], 1.0e-9) ** 0.25


def main(dest, wordnet):
    s = Space(ROOT)
    train, *blocks = layout(wordnet, s)
    words = json.loads((dest / "terms.json").read_text())
    assert words == list(s.index)
    g = groups(wordnet, s)
    ep = np.stack([np.r_[a, b] for a, b in episodes(g[1::2], 400, 782)])

    def evaluate(name):
        code = np.fromfile(dest / (name + ".bin"), dtype="u1").reshape(len(words), -1)
        x = unpack(code)
        correct = []
        for rows in blocks:
            z = np.einsum("ij,ikj->ik", x[rows[:, 0]], x[rows[:, 1:]])
            correct.append(int((z[:, 0] > z[:, 1:].max(1)).sum()))
        k = []
        for part in np.array_split(ep, 10):
            m = x[part]
            k.append(m @ m[:, :10].transpose(0, 2, 1))
        acc = int(
            (predict(np.concatenate(k)).argmax(2) == np.arange(5).repeat(3)).sum()
        )
        print(name, code.nbytes, correct, acc, flush=True)

    for name in ["layers", "landmarks", "scrambled"]:
        evaluate(name)
        y = np.load(dest / (name + ".npy"))
        pack(whiten(y, 384)).tofile(dest / (name + "384.bin"))
        evaluate(name + "384")
    raw = np.hstack([np.load(dest / (n + ".npy")) for n in ["layers", "landmarks"]])
    y = whiten(raw, 768)
    for n in [128, 256, 512, 768]:
        name = "mixed" + str(n)
        pack(y[:, -n:]).tofile(dest / (name + ".bin"))
        evaluate(name)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
