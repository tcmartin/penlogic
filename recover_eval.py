"""Test a second quantized view for close decisions, using only existing development probes."""

import sys, json
from pathlib import Path
import numpy as np
from fit_wide import layout, features
from weight_space import ROOT, Space
from fold_eval import unpack
from edge_pack import collect


def main(folder, edge, wordnet):
    table = collect(edge)
    s = Space(ROOT)
    _, *tests = layout(wordnet, s)
    rows = np.vstack(tests)
    wide = features(rows, s) @ np.array(
        json.loads((ROOT / "wide/metric.json").read_text())
    )

    def similarity(x):
        return np.einsum("ij,ikj->ik", x[rows[:, 0]], x[rows[:, 1:]])

    def view(d):
        return unpack(
            np.fromfile(folder / f"mixed{d}.bin", dtype="u1").reshape(len(table), -1)
        )

    base = similarity(view(256))
    counts = np.cumsum(list(map(len, tests)))[:-1]
    for d in (512, 768):
        v = view(d)
        for bits in (1, 2, 4):
            x = (
                np.sign(v)
                if bits == 1
                else (
                    np.sign(v) * (1 + 2 * (np.abs(v) > 1 / np.sqrt(d)))
                    if bits == 2
                    else v
                )
            )
            x = x / np.linalg.norm(x, axis=1, keepdims=True)
            z = similarity(x)
            for k in (0, 24):
                scores = z.copy()
                if k:
                    for i, row in enumerate(rows):
                        ranks = {v: k - r for r, v in enumerate(table[row[0], :k])}
                        for j, p in enumerate(row[1:]):
                            if p in ranks:
                                scores[i, j] = 1 + ranks[p]
                print(
                    d,
                    bits,
                    k,
                    [(b.argmax(1) == 0).sum().item() for b in np.split(scores, counts)],
                    int((scores.argmax(1) == wide.argmax(1)).sum()),
                    flush=True,
                )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
