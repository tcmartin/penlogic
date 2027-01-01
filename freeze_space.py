"""Compare identical fits with real or permuted lexical identities. Store aggregate weights only."""

from bank import encode, extend, load
from fit_space import features, fit, data
from weight_space import ROOT, Space
import numpy as np
import json, sys


def main(path):
    x, y, p = load()
    rows = list(data(path))
    assert np.array_equal([r[2] for r in rows], y)
    test = p == 0
    train = ~test
    print("train", train.sum(), "test", test.sum(), flush=True)

    def run(name, f):
        w = fit(f[train], y[train])
        pred = (f[test] @ w).argmax(1)
        correct = pred == y[test]
        print(name, correct.sum(), round(correct.mean() * 100, 2), flush=True)
        return w, correct

    run("lexical", x[:, :, :6])
    run("coverage", x[:, :, :8])
    run("output", x[:, :, list(range(8)) + list(range(32, 38))])
    _, base = run("all metrics", x)
    pooled = np.load(ROOT / "pooled.npz")
    z, m = extend(x, pooled["q"], pooled["a"], y, train)
    w, good = run("metrics + bank", z)
    assert np.isfinite(w).all() and np.isfinite(m).all()
    m.astype("<f4").tofile(ROOT / "bank.f32")
    (ROOT / "fit.json").write_text(json.dumps(w.tolist()))
    np.save(ROOT / "audit.npy", z[test] @ w)
    print("bank gains", sum(good & ~base), "losses", sum(base & ~good), flush=True)
    s = Space(ROOT)
    rng = np.random.default_rng(233)
    perm = rng.permutation(len(s.index))
    s.index = {k: int(perm[v]) for k, v in s.index.items()}
    scrambled = np.array(list(features(s, rows)))
    q, a = encode(rows, s)
    control, _ = extend(scrambled, q, a, y, train)
    _, bad = run("permuted metrics + bank", control)
    print("real wins", sum(good & ~bad), "permuted wins", sum(bad & ~good), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
