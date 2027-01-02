"""The general composition solver (icl.compose, what api.solve uses) on the blind-2 grid families, against the
cell-rule learner alone. 20 tasks per family, 3 demonstration pairs, exact grids.
  python -m bench.grid_compose"""
import os, sys, json, random
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench import grid_bench as B
from icl import compose as C, grids as GR

S = C.ComposeSolver(max_depth=2, fit_depth=1, prefit=True, threshold=0.0)
rng = random.Random(11)
res = {}
FAMS = os.environ.get("FAMS", ",".join(B.BLIND2)).split(",")
for fam in FAMS:
    a = b = 0
    for _ in range(20):
        train, (ti, to) = B.make(fam, rng)
        f, _ = GR.fit_cellwise(train)
        p = f(ti) if f else None
        a += p is not None and np.array_equal(p, to)
        r = S.solve([(x.tolist(), y.tolist()) for x, y in train], ti.tolist())
        b += r.answer is not None and np.array_equal(np.array(r.answer), to)
    res[fam] = {"cell_rules": a / 20, "compose": b / 20}
    print(fam, res[fam], flush=True)
json.dump(res, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", os.environ.get("OUT", "grid_compose.json")), "w"), indent=1)
