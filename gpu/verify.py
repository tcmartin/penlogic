"""Check that every GPU op gives exactly the CPU transform's result on random grids."""
import random, sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gpu import tdsl
from arcsolve.transforms import build
dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
CPU = dict(build())
rng = random.Random(0)
grids = []
for _ in range(400):
    h, w = rng.randint(1, 16), rng.randint(1, 16)
    cs = rng.sample(range(10), rng.randint(1, 4))
    p0 = rng.random()
    grids.append(tuple(tuple(0 if rng.random() < p0 else rng.choice(cs) for _ in range(w)) for _ in range(h)))
X, H, W = tdsl.to_batch(grids, dev)
bad = 0
for name, op in tdsl.OPS:
    Xo, Ho, Wo, okk = op(X, H, W)
    nb = 0
    for i, g in enumerate(grids):
        try:
            c = CPU[name](g)
        except Exception:
            c = None
        if c is not None and (len(c) > 30 or len(c[0]) > 30 or len(c) == 0 or len(c[0]) == 0):
            c = None
        gq = tdsl.from_batch(Xo, Ho, Wo, i) if bool(okk[i]) else None
        if c != gq:
            nb += 1
            if nb <= 1:
                print(name, "mismatch", g, "cpu", c, "gpu", gq)
    print(f"{name:14s} mismatches {nb}")
    bad += nb
print("total mismatches", bad)
