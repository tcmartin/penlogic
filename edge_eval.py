"""Compare ranking recovery against the wide metric on reused development questions."""

import sys
from pathlib import Path
import numpy as np
from fit_wide import layout, features
from weight_space import Space, ROOT
from edge_pack import collect
from fold_eval import unpack
import json


def main(folder, wordnet, codes, exact):
    table = collect(folder)
    ref = collect(exact)
    for k in [1, 8, 24]:
        print(
            "recall",
            k,
            np.mean([len(set(a[:k]) & set(b[:k])) / k for a, b in zip(ref, table)]),
            len(ref),
            flush=True,
        )
    s = Space(ROOT)
    _, *tests = layout(wordnet, s)
    rows = np.vstack(tests)
    x = unpack(np.fromfile(codes, dtype="u1").reshape(len(table), -1))
    base = np.einsum("ij,ikj->ik", x[rows[:, 0]], x[rows[:, 1:]])
    wide = features(rows, s) @ np.array(
        json.loads((ROOT / "wide/metric.json").read_text())
    )
    print(
        "wide",
        [
            (b.argmax(1) == 0).sum().item()
            for b in np.split(wide, np.cumsum(list(map(len, tests)))[:-1])
        ],
        flush=True,
    )
    for k in [0, 8, 16, 24, 32, 48, 64]:
        z = base.copy()
        for i, row in enumerate(rows):
            ranks = {v: k - r for r, v in enumerate(table[row[0], :k])}
            for j, p in enumerate(row[1:]):
                if p in ranks:
                    z[i, j] = 1 + ranks[p]
        print(
            "neighbors",
            k,
            "hits",
            [
                (b.argmax(1) == 0).sum().item()
                for b in np.split(z, np.cumsum(list(map(len, tests)))[:-1])
            ],
            "match wide",
            int((wide.argmax(1) == z.argmax(1)).sum()),
            len(z),
            flush=True,
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]))
