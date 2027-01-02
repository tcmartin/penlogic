"""Ported ICL grid ops against ICL's own callables (gridops.arc_ops wrappers over the vendored transforms).
python -m tests.test_symops [N_TASKS] [N_RANDOM]"""
import glob, json, random, sys
import numpy as np, torch
sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-icl")
from icl import gridops as GO
from gpud.kernels import symops, arcops
from gpud.kernels.grids import pack_tasks
nt = int(sys.argv[1]) if len(sys.argv) > 1 else 40
nr = int(sys.argv[2]) if len(sys.argv) > 2 else 200
ops = GO.arc_ops()
grids = []
for f in sorted(glob.glob("/home/trevor/Projects/Research/penlogic/arc-data/data/training/*.json"))[:nt]:
    t = json.load(open(f))
    for pr in t["train"] + t["test"]:
        grids.append(pr["input"]); grids.append(pr["output"])
rng = random.Random(0)
for _ in range(nr):     # random sparse symmetric-ish grids
    h, w = rng.randint(1, 20), rng.randint(1, 20)
    g = [[0] * w for _ in range(h)]
    for _ in range(rng.randint(0, h * w // 3)):
        y, x, c = rng.randrange(h), rng.randrange(w), rng.randint(1, 9)
        g[y][x] = c; g[h - 1 - y][x] = c if rng.random() < 0.7 else g[h - 1 - y][x]
    grids.append(g)
X, H, W = pack_tasks([{"train": [], "test": [{"input": g}]} for g in grids])[:3]
Xt, Ht, Wt = torch.from_numpy(X), torch.from_numpy(H), torch.from_numpy(W)
bad_total = 0
for name, fn in symops.ICL_OPS.items():
    if name not in ops:
        print(f"{name:22s} not in ICL's pool (deduplicated away)"); continue
    f = ops[name][1]
    parts = [fn(Xt[i:i + 24], Ht[i:i + 24], Wt[i:i + 24]) for i in range(0, len(Xt), 24)]   # bounded memory
    xo = torch.cat([a for a, _ in parts]); ok = torch.cat([b for _, b in parts])
    ok = ok & ~((xo > 9) & arcops.valid_mask(Ht, Wt)).flatten(1).any(1)
    bad = none_cpu = 0
    for i, g in enumerate(grids):
        c = f(tuple(tuple(r) for r in g))
        q = tuple(tuple(int(v) for v in r) for r in xo[i, :Ht[i], :Wt[i]].tolist()) if bool(ok[i]) else None
        none_cpu += c is None
        if c != q:
            bad += 1
            if bad <= 2:
                print("  mismatch", name, i, "cpu", None if c is None else len(c), "gpu", None if q is None else len(q))
    bad_total += bad
    print(f"{name:22s} grids {len(grids)}  mismatches {bad}  (CPU None {none_cpu})")
print("TOTAL mismatches", bad_total)
sys.exit(1 if bad_total else 0)
