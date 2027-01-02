"""Compress six raw Glimmer Q/K projections into a one-bit associative lookup per axis."""

import sys, json, time, hashlib
from pathlib import Path
import numpy as np
from inspect_binding import unit, project
from tensor_shelf import Shelf
from weight_space import ROOT
from fold_eval import unpack
from episode_fit import groups, episodes
from weight_space import Space


def main(folder, index, wordnet, codes):
    start = time.monotonic()
    names = json.loads((ROOT / "terms.json").read_text())
    heads = json.loads((folder / "screen.json").read_text())[:6]
    with Shelf(index) as s:
        blocks = []
        for _, l, h in heads:
            for name, i in [("q", h), ("k", h // 16)]:
                x, norm = project(s, l, name, [i], list(range(128)))
                blocks.append(x[0] * np.sign(norm[:, None]))
    matrix = np.vstack(blocks)
    words = np.memmap(ROOT / "wide/0", dtype="i1", mode="r").reshape(-1, 6656)
    rows = np.empty((len(names), 12, 16), dtype="u1")
    for i in range(0, len(names), 512):
        x = words[i : i + 512].astype("f") @ matrix.T
        rows[i : i + 512] = np.packbits(x > 0, axis=1).reshape(-1, 12, 16)
        if i % 4096 == 0:
            print(i, "elapsed", round(time.monotonic() - start, 1), flush=True)
    with (folder / "binding.bin").open("xb") as f:
        f.write(hashlib.sha256("\n".join(names).encode()).digest())
        rows.tofile(f)
    print("bytes", rows.nbytes + 32, flush=True)
    g = groups(wordnet, Space(ROOT))
    cases = list(episodes(g[::2], 250, 317)) + list(episodes(g[1::2], 400, 782))
    terms = np.stack([np.r_[a, b] for a, b in cases])

    def sim(u, v):
        A = u[terms[:, 10:]]
        B = v[terms[:, :10]]
        return (A @ B.transpose(0, 2, 1)).reshape(len(terms), 15, 5, 2).mean(3)

    small = unpack(np.fromfile(codes, dtype="u1").reshape(len(rows), -1))
    feats = [sim(small, small)]
    for h in range(0, 12, 2):
        q, k = [
            (np.unpackbits(rows[:, i], axis=1).astype("f") * 2 - 1) / np.sqrt(128.0)
            for i in (h, h + 1)
        ]
        feats.extend([sim(q, k), sim(q, q), sim(k, k)])
    z = np.stack(feats, axis=-1)
    z -= z.mean(2, keepdims=True)
    target = np.tile(np.eye(5).repeat(3, axis=0) - 0.2, (250, 1))
    tr = z[:250].reshape(-1, z.shape[-1])
    w = np.linalg.solve(tr.T @ tr + np.eye(tr.shape[1]), tr.T @ target.ravel())
    (folder / "binding.json").write_text(json.dumps(w.tolist()))
    pred = (z[250:] @ w).argmax(2)
    print(
        "one-bit plus fold",
        int((pred == np.arange(5).repeat(3)).sum()),
        "of",
        pred.size,
        "seconds",
        round(time.monotonic() - start, 1),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:])
