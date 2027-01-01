"""math-freeze-5 decision: frameform2, then math-freeze-4 on the raw text, then freeze-4 on the
canonical rewrite, then the structure roleform (freeze-2). Reads run5.py outputs; counts only.
usage: decide5.py RESULTS.json [RESULTS2.json ...]"""
import sys, json
from fractions import Fraction
ORDER = ["ff2", "f4", "f4c", "role"]
res = {}
for p in sys.argv[1:]:
    res.update(json.load(open(p)))
a = r = 0
for x in res.values():
    p = next((x[k] for k in ORDER if x.get(k) is not None), None)
    a += p is not None
    r += p is not None and Fraction(p) == Fraction(x["gold"])
w = a - r
print("n %d answered %d right %d wrong %d precision %.1f%% accuracy %.1f%% score(right-2*wrong) %d" % (
    len(res), a, r, w, 100.0 * r / max(a, 1), 100.0 * r / len(res), r - 2 * w))
