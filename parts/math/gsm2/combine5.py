"""Combine freeze-5 components under several orders; counts only. usage: combine5.py OUT.json [OUT2.json ...]"""
import sys, json, collections
from fractions import Fraction
ORDERS = {"f4>f4c": ["f4", "f4c"], "f4>f4c>role": ["f4", "f4c", "role"], "f4>f4c>role>ff2": ["f4", "f4c", "role", "ff2"],
          "role>ff2>f4>f4c": ["role", "ff2", "f4", "f4c"], "ff2>role>f4>f4c": ["ff2", "role", "f4", "f4c"],
          "role": ["role"], "ff2": ["ff2"], "ff2>f4>f4c>role": ["ff2", "f4", "f4c", "role"]}
res = {}
for p in sys.argv[1:]:
    res.update(json.load(open(p)))
ok = lambda p, g: p is not None and Fraction(p) == Fraction(g)
for name, order in ORDERS.items():
    a = r = 0
    for x in res.values():
        p = next((x[k] for k in order if x.get(k) is not None), None)
        a += p is not None; r += ok(p, x["gold"])
    print("%-20s answered %4d right %4d wrong %4d  score(+1/-2) %5d" % (name, a, r, a - r, r - 2 * (a - r)))
C = collections.Counter()
for x in res.values():
    if x["role"] is not None and x["ff2"] is not None:
        C["both"] += 1; C["agree"] += x["role"] == x["ff2"]
    for k in ("role", "ff2"):
        if x[k] is not None and x["f4"] is not None:
            C[k + "_with_f4"] += 1; C[k + "_agree_f4"] += Fraction(x[k]) == Fraction(x["f4"])
print(dict(C))
