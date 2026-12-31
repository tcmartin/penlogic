"""Entry point: run solver families in priority order, keep candidates that reproduce every
demonstration, and return up to two distinct attempts per test input."""
import sys, time
from pathlib import Path
from .g import G, shape, ok
from . import search

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def legacy(demos, queries):
    import compose_grid
    out = compose_grid.solve_task(demos, queries)
    key = out[0][1]
    if key and key[0] in ("identity-fallback",):
        return None
    return [G(z) for z, k in out], "legacy:" + str(key[0])


def solve(demos, queries, budget=20.0, info=None):
    from . import families
    info = {} if info is None else info
    t0 = time.process_time()
    tin = [G(a) for a, b in demos]
    tout = [G(b) for a, b in demos]
    qs = [G(q) for q in queries]
    cands = []  # (priority, method, preds)

    def add(pri, method, preds):
        if preds is None or len(preds) != len(qs) or not all(ok(p) and all(0 <= v <= 9 for r in p for v in r) for p in preds):
            return
        cands.append((pri, len(cands), method, [G(p) for p in preds]))

    for pri, method, preds in families.run_all(tin, tout, qs, t0, budget):
        add(pri, method, preds)

    left = budget - (time.process_time() - t0)
    for cost, path, preds in search.search(tin, tout, qs, budget=max(1.0, left * 0.7)):
        add(10 + cost, "search:" + ">".join(path), preds)
    try:
        r = legacy(demos, queries)
        if r:
            add(60 if not r[1].startswith("legacy:cells") else 80, r[1], r[0])
    except Exception:
        pass
    cands.sort()
    attempts = [[] for _ in qs]
    methods = []
    for pri, _, method, preds in cands:
        for i, p in enumerate(preds):
            if p not in attempts[i] and len(attempts[i]) < 2:
                attempts[i].append(p)
        if method not in methods:
            methods.append(method)
        if all(len(a) >= 2 for a in attempts):
            break
    info["method"] = methods[0] if methods else "none"
    info["methods"] = methods[:2]
    return attempts
