"""Summarise tune rows: top-plan accuracy, formal check precision, and agreement gates."""
import json, sys
from fractions import Fraction
rows = [json.loads(l) for l in open(sys.argv[1])]
ok = lambda p, g: p is not None and Fraction(p) == Fraction(g)
n = len(rows)
print("n", n)
for k in range(len(rows[0]["models"])):
    print("model %d top1 %d" % (k, sum(ok(r["models"][k]["pred"], r["gold"]) for r in rows)))
fr = [r for r in rows if r.get("formal") is not None]
print("formal forced", len(fr), "right", sum(ok(r["formal"], r["gold"]) for r in fr))
ag = [r for r in fr if ok(r["models"][0]["pred"], r["formal"])]
print("formal == top plan", len(ag), "right", sum(ok(r["formal"], r["gold"]) for r in ag))
