"""Compare the packaged scorer to both WordNet and the prior seven-view scorer."""

import sys
from pathlib import Path
import numpy as np
from fit_wide import layout, features
from weight_space import Space, ROOT
from folded_space import Folded
import json


def main(bundle, path):
    s = Space(ROOT)
    packed = Folded(bundle / "chat.plc")
    terms = list(packed.index)
    assert terms == list(s.index)
    metric = np.array(json.loads((ROOT / "wide/metric.json").read_text()))
    total = np.zeros(6, dtype="i8")
    for group in layout(path, s)[1:]:
        wide = (features(group, s) @ metric).argmax(1)
        picks = []
        for a, *opts in group:
            labels = [terms[i] for i in opts]
            chosen = packed.choose(terms[a], labels)
            picks.append(labels.index(chosen) if chosen is not None else -1)
        p = np.array(picks)
        counts = np.array(
            [
                len(p),
                sum(wide == 0),
                sum(p == 0),
                sum(p == wide),
                sum((p == 0) & (wide != 0)),
                sum((p != 0) & (wide == 0)),
            ]
        )
        print(
            "rows, wide hits, deployed hits, same answer, gains, losses",
            counts.tolist(),
            flush=True,
        )
        total += counts
    print("total", total.tolist())


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
