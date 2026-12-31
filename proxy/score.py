"""Proxy scores for a run (normally a holdout run made with --loo).

    python3 -S proxy/score.py RUN_NAME [RUN_NAME ...]

For each set it prints:
  raw       ordinary pass@2 and first-attempt score
  sized     ARC-AGI-1 tasks reweighted so their test-grid sizes follow the ARC-AGI-2-only mix
            (larger grids, which predict failure; see ARC-MAP.md)
  loo       a task keeps its score only if the solver also predicts every demonstration output
            from the other demonstrations (leave-one-demo-out), i.e. the rule is not a lucky fit
  proxy     sized + loo together (ARC-AGI-1); loo for ARC-AGI-2-only
"""
import json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = Path(os.environ.get("ARC_RUNS", HERE.parent / "arc-runs"))
EDGES = [0, 50, 100, 200, 400, 901]


def bucket(a):
    for i, (lo, hi) in enumerate(zip(EDGES, EDGES[1:])):
        if lo <= a < hi:
            return i


def weights(F):
    ref, a1 = [0] * 5, [0] * 5
    for r in F:
        (ref if r["set"] == "arc2new" else a1)[bucket(r["test_area"])] += 1
    ref = [x / sum(ref) for x in ref]
    a1 = [x / sum(a1) for x in a1]
    return [r / a for r, a in zip(ref, a1)]


def main(names):
    F = {(r["set"], r["id"]): r for r in json.loads((HERE / "features.json").read_text())}
    W = weights(F.values())
    for name in names:
        d = json.loads((RUNS / f"{name}.json").read_text())
        print(f"== {name} (split {d['split']}, budget {d['budget']})")
        for s in ("arc1", "arc2new"):
            rs = [r for r in d["rows"] if r["set"] == s]
            if not rs:
                continue
            sc = lambda r: sum(b for a, b in r["res"]) / len(r["res"])
            s1 = lambda r: sum(a for a, b in r["res"]) / len(r["res"])
            has_loo = any("loo" in r for r in rs)
            lo = lambda r, f: f(r) if (not has_loo or (r.get("loo") and all(r["loo"]))) else 0.0
            w = [W[bucket(F[(s, r["id"])]["test_area"])] if s == "arc1" else 1.0 for r in rs]
            n = len(rs)
            raw2, raw1 = sum(map(sc, rs)), sum(map(s1, rs))
            sz2 = sum(wi * sc(r) for wi, r in zip(w, rs)) / sum(w)
            sz1 = sum(wi * s1(r) for wi, r in zip(w, rs)) / sum(w)
            l2 = sum(lo(r, sc) for r in rs)
            l1 = sum(lo(r, s1) for r in rs)
            p2 = sum(wi * lo(r, sc) for wi, r in zip(w, rs)) / sum(w)
            p1 = sum(wi * lo(r, s1) for wi, r in zip(w, rs)) / sum(w)
            print(f"{s:8s} n={n:3d}  raw {raw2:6.2f} ({100*raw2/n:5.1f}%) first {100*raw1/n:5.1f}%"
                  f" | sized {100*sz2:5.1f}% first {100*sz1:5.1f}%"
                  + (f" | loo {100*l2/n:5.1f}% first {100*l1/n:5.1f}% | PROXY {100*p2:5.1f}% first {100*p1:5.1f}%" if has_loo else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
