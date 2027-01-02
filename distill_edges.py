"""Cache the strongest neighbors of the frozen seven-view PenLogic metric, without any questions."""

import json, sys, time
from pathlib import Path
import numpy as np
from weight_space import ROOT, WIDTHS


def main(folder, codes=None):
    start = time.monotonic()
    folder.mkdir()
    terms = json.loads((ROOT / "terms.json").read_text())
    n = len(terms)
    weights = json.loads((ROOT / "wide/metric.json").read_text())
    views = []
    for j, width in enumerate((*WIDTHS, 6656, 6656)):
        path = ROOT / str(j) if j < 5 else ROOT / "wide" / str(j - 5)
        x = np.memmap(path, mode="r", dtype="i1", shape=(n, width)).astype("f")
        x /= np.maximum(1e-8, np.linalg.norm(x, axis=1, keepdims=True))
        views.append(x)
    if codes:
        from fold_eval import unpack

        small = unpack(np.fromfile(codes, dtype="u1").reshape(n, -1)).astype("f")
    step = 512 if codes else 1024
    for lo in range(0, n, step):
        end = min(lo + step, n)
        if codes:
            # Limit expensive comparisons to the compact model's 96 nearest words.
            approx = small[lo:end] @ small.T
            approx[np.arange(end - lo), np.arange(lo, end)] = -np.inf
            candidates = np.argpartition(-approx, 95, axis=1)[:, :96].copy()
            z = np.zeros(candidates.shape, dtype="f")
            for w, x in zip(weights, views):
                for j in range(0, end - lo, 16):
                    subset = candidates[j : j + 16]
                    z[j : j + 16] += w * np.einsum(
                        "ij,ikj->ik", x[lo + j : lo + j + len(subset)], x[subset]
                    )
        else:
            z = np.zeros((end - lo, n), dtype="f")
            for w, x in zip(weights, views):
                z += w * (x[lo:end] @ x.T)
            z[np.arange(end - lo), np.arange(lo, end)] = -np.inf
        i = np.argpartition(-z, 63, axis=1)[:, :64]
        take = lambda v: np.take_along_axis(z, v, axis=1)
        i = np.take_along_axis(i, np.argsort(-take(i), axis=1), axis=1)
        scores = take(i) / sum(weights)
        assert np.isfinite(scores).all()
        if codes:
            i = np.take_along_axis(candidates, i, axis=1)
        np.savez(folder / str(lo), ids=i.astype("<u2"), scores=scores)
        print(end, round(time.monotonic() - start, 2), flush=True)
    (folder / "terms.json").write_text(json.dumps(terms))


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:])
