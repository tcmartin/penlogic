"""Service round trip on any device: every linalg kernel against its numpy fallback (and the continual agent's
own SuffRidge / Scatter when importable). Run: python -m tests.test_linalg SOCKET"""
import sys, time
import numpy as np
from gpud.client import GPU
from gpud import cpu

sock = sys.argv[1] if len(sys.argv) > 1 else None
g = GPU("test", socket_path=sock, autostart=False, wait=5, fallback=False)
rng = np.random.default_rng(0)
bad = 0
def check(name, a, b, tol=1e-9):
    global bad
    a = a if isinstance(a, tuple) else (a,)
    b = b if isinstance(b, tuple) else (b,)
    errs = [float(np.max(np.abs(np.asarray(x, np.float64) - np.asarray(y, np.float64))) / max(1e-30, float(np.max(np.abs(np.asarray(y, np.float64))))))
            if np.size(y) else 0.0 for x, y in zip(a, b)]
    ok = len(a) == len(b) and all(e <= tol for e in errs)
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {name:28s} rel err {max(errs):.2e}")

X = rng.standard_normal((5000, 64)); Y = rng.standard_normal((5000, 3)); w = rng.random(5000)
check("gram", g.call("linalg.gram", X, Y), cpu.gram({}, X, Y))
check("gram weighted", g.call("linalg.gram", X, Y, w), cpu.gram({}, X, Y, w))
check("gram no Y", g.call("linalg.gram", X), cpu.gram({}, X))
lab = rng.integers(0, 4, 5000); grp = rng.integers(0, 50, 5000)
check("scatter", g.call("linalg.scatter", X, lab, grp), cpu.scatter({}, X, lab, grp))
A, B = cpu.gram({}, X, Y)
check("ridge", g.call("linalg.ridge", A, B, lam=2.0), cpu.ridge({"lam": 2.0}, A, B))
check("ridge sweep", g.call("linalg.ridge", A, B, lam=[0.1, 1.0, 10.0]), cpu.ridge({"lam": [0.1, 1.0, 10.0]}, A, B))
check("ridge cholesky", g.call("linalg.ridge", A, B, lam=2.0, method="cholesky"), cpu.ridge({"lam": 2.0}, A, B))
P0 = np.eye(64) / 2.0; W0 = np.zeros((64, 3))
P, W = g.call("linalg.rls", P0, W0, X, Y, block=300)
check("rls == ridge on all rows", W, cpu.ridge({"lam": 2.0}, A, B), tol=1e-8)
check("rls vs cpu rls", (P, W), cpu.rls({"block": 300}, P0, W0, X, Y))
Sw, Sb = cpu.scatter({}, X, lab, grp)
nw = int(sum(np.sum(np.bincount(lab[grp == e])[np.bincount(lab[grp == e]) >= 2] - 1) for e in range(50)))
check("adapter", g.call("linalg.adapter", Sw, Sb, nw=nw, nb=300, r=8), cpu.adapter({"nw": nw, "nb": 300, "r": 8}, Sw, Sb), tol=1e-6)
Fs = rng.standard_normal((40, 10, 32)); Yo = np.eye(3)[rng.integers(0, 3, (40, 10))]; Fq = rng.standard_normal((40, 4, 32))
check("kernel_ridge", g.call("linalg.kernel_ridge", Fs, Yo, Fq), cpu.kernel_ridge({}, Fs, Yo, Fq))
T = rng.integers(-100, 100, (1000, 16)).astype(np.int8); ids = rng.integers(0, 1000, 300); off = np.array([0, 5, 5, 100, 300])
check("pool", g.call("linalg.pool", T, ids, off, scale=0.002), cpu.pool({"scale": 0.002}, T, ids, off), tol=1e-6)
Wp = rng.standard_normal((5, 64)).astype(np.float32); Xs = X.astype(np.float32); ys = rng.integers(0, 5, 5000)
check("perceptron_score", g.call("linalg.perceptron_score", Wp, Xs), cpu.perceptron_score({}, Wp, Xs), tol=0)
Up = np.zeros((5, 64))
for bs in (1, 64):
    r = g.call("linalg.perceptron_epoch", Wp, Xs[:800], ys[:800], Up, batch=bs, epochs=2)
    check(f"perceptron_epoch batch {bs}", r, cpu.perceptron_epoch({"batch": bs, "epochs": 2}, Wp, Xs[:800], ys[:800], Up), tol=1e-5)
wt = rng.standard_normal((1 << 12) + 7).astype(np.float32); feats = rng.integers(0, 2**63, (2000, 20)).astype(np.uint64) * 2 + 1
nf = rng.integers(5, 21, 2000)
check("hashed.score", g.call("hashed.score", wt, feats, nf, bits=12, nclass=7), cpu.hashed_score({"bits": 12, "nclass": 7}, wt, feats, nf), tol=1e-6)
ut = np.zeros(len(wt)); cls = rng.integers(0, 7, 2000); d = rng.choice([-1.0, 1.0], 2000); c = np.arange(2000)
check("hashed.update", g.call("hashed.update", wt, ut, feats, cls, d, c, nf, bits=12), cpu.hashed_update({"bits": 12}, wt, ut, feats, cls, d, c, nf), tol=1e-7)
# the continual agent's own classes, read-only
try:
    sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-continual")
    from continual.weights import SuffRidge, Scatter
    sr = SuffRidge(64, 3, lam=2.0)
    for s in range(0, 5000, 500):
        sr.update(X[s:s + 500], Y[s:s + 500])
    A2, B2 = g.call("linalg.gram", X, Y)
    check("gram vs continual SuffRidge", (A2, B2), (sr.A, sr.b))
    check("ridge vs SuffRidge.solve", g.call("linalg.ridge", A2, B2, lam=2.0), sr.solve())
    sc = Scatter(64)
    for e in range(50):
        sc.update(X[grp == e], lab[grp == e])
    Sw2, Sb2 = g.call("linalg.scatter", X, lab, grp)
    check("scatter vs continual Scatter", (Sw2, Sb2), (sc.Sw, sc.Sb))
    sc.nw, sc.nb  # noqa
    Wa, ea = g.call("linalg.adapter", Sw2, Sb2, nw=sc.nw, nb=sc.nb, r=8)
    Wc, ec = sc.adapter(8)
    check("adapter vs Scatter.adapter (|W|)", (np.abs(Wa), ea), (np.abs(Wc), ec), tol=1e-6)
except ImportError as e:
    print("continual agent's code not importable:", e)
print("stats", g.stats())
print("FAILURES", bad)
sys.exit(1 if bad else 0)
