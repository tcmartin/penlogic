"""Replay the frozen noun fit as a stream. Test seven-view transfer on unseen verb classes."""

from collections import defaultdict
import json, sys
from pathlib import Path
import numpy as np
from episode_fit import groups, episodes
from fit_wide import verbs
from wide_labels import gram, predict, fit
from weight_space import ROOT, Space


def main(path):
    s = Space(ROOT)
    noun = groups(path, s)[::2]
    exclude = {t for group in noun for t in group}
    g = defaultdict(list)
    seen = set()
    for a, b in verbs(path, s, exclude):
        if a in seen:
            continue
        seen.add(a)
        g[b].append(a)
    v = [x for x in g.values() if len(x) >= 5]
    print("verb groups", len(v), "distinct words", sum(map(len, v)), flush=True)
    train = list(episodes(noun, 250, 317))
    test = list(episodes(v, 200, 7912))
    rows = np.array([np.r_[a, b] for a, b in train + test])
    k = np.stack([gram(rows, s, j) for j in range(7)])
    w = np.array(json.loads((ROOT / "wide" / "label-kernel.json").read_text()))
    assert np.allclose(fit(k), w)
    if len(sys.argv) > 2:
        sys.path.insert(0, sys.argv[2])
        from continual.weights import SuffRidge

        stream = SuffRidge(7, 1, lam=1.0)
        f = np.stack([predict(m[:250]) for m in k], axis=-1)
        target = (np.eye(5).repeat(3, axis=0) - 0.2).ravel()
        for sample in f:
            stream.update(
                (sample - sample.mean(1, keepdims=True)).reshape(-1, 7), target
            )
        z = np.maximum(0, stream.solve().ravel())
        z *= 2 / z.sum()
        print("sequential fit max absolute difference", np.abs(w - z).max(), flush=True)
        assert np.allclose(w, z)
    for name, m, weights in [
        ("prior", k[:5], s.kernel),
        ("combined", k, w),
        ("wide", k[5:], fit(k[5:])),
    ]:
        pred = predict(np.einsum("i,ijkl->jkl", weights, m[:, 250:])).argmax(2)
        print(
            name,
            int((pred == np.arange(5).repeat(3)).sum()),
            "of",
            pred.size,
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1])
