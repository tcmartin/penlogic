"""Score a weight file on a split; print the coverage/precision curve over the margin.
usage: evaluate.py WEIGHTS SPLIT START END OUT.jsonl"""
import json, sys, time
sys.path.insert(0, "gsm2")
from fractions import Fraction
from data import load
from solver import prepare, candidates, decide, show
wf, split, start, end, outp = sys.argv[1:6]
w = json.load(open(wf))["w"]
items = load(split)[int(start):int(end)]
rows = []
for x in items:
    prob = prepare(x["question"])
    cands = candidates(prob, w)
    ans, margin, top = decide(cands or [])
    g = Fraction(x["answer"])
    reach = bool(cands) and any(cd[1].val == g for cd in cands)
    rows.append({"id": x["id"], "pred": None if ans is None else str(ans), "margin": margin if margin is None or margin != float("inf") else 1e9,
                 "correct": ans is not None and ans == g, "reach": reach, "expr": show(top[1]) if top else None, "gold": x["answer"]})
with open(outp, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
n = len(rows)
ans = sorted([r for r in rows if r["pred"] is not None], key=lambda r: -r["margin"])
print("n=%d with plan=%d reach=%d top1=%d" % (n, len(ans), sum(r["reach"] for r in rows), sum(r["correct"] for r in rows)))
for k in (10, 20, 40, 60, 80, 100, 150, 200, 300, 400):
    if k <= len(ans):
        c = sum(r["correct"] for r in ans[:k])
        print("  top %4d by margin: correct %4d precision %.2f  (margin >= %.2f)" % (k, c, c / k, ans[k - 1]["margin"]))
