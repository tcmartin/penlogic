"""Fit the source-selection weights in solve.WEIGHTS on dev dumps only.

usage: python3.12 select_fit.py results/dev-*-vN.jsonl
Coordinate search over a small grid; objective = dev pass@1 (summed over the
given files). Prints the best weights; paste them into solve.WEIGHTS.
"""
import json
import sys

import solve


def load(paths):
    recs = []
    for p in paths:
        for l in open(p):
            r = json.loads(l)
            if r.get("split") != "dev" or "all" not in r:
                continue
            recs.append(r)
    return recs


def evaluate(recs, w):
    ok = 0
    for r in recs:
        best, bs = None, None
        for c in r["all"]:
            s = solve.score(c["features"], w)
            if bs is None or s > bs:
                best, bs = c, s
        if best is not None and bs >= w["min_score"] and best["passed"]:
            ok += 1
    return ok


def oracle(recs):
    return sum(1 for r in recs if any(c["passed"] for c in r["all"]))


def main():
    recs = load(sys.argv[1:])
    w = dict(solve.WEIGHTS)
    grid = [-12, -8, -6, -4, -3, -2, -1, -0.5, 0, 0.5, 1, 2, 3, 4, 6, 8, 12]
    cur = evaluate(recs, w)
    print("tasks", len(recs), "oracle (any candidate passes)", oracle(recs), "start", cur)
    for it in range(4):
        changed = False
        for k in sorted(w):
            if k == "search_base":
                continue  # fixed scale
            best_v, best = w[k], cur
            for v in grid + ([-99] if k == "min_score" else []):
                w2 = dict(w, **{k: v})
                sc = evaluate(recs, w2)
                if sc > best or (sc == best and abs(v) < abs(best_v)):
                    best, best_v = sc, v
            if best_v != w[k]:
                w[k] = best_v
                cur = best
                changed = True
        print("iter", it, cur)
        if not changed:
            break
    print(json.dumps(w, indent=1))


if __name__ == "__main__":
    main()
