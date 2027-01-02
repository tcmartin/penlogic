import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nnstruct import relations
from myrelations import R
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval"))
KEYS = {"more": ("subject", "than", "thing"), "times": ("subject", "than", "thing"), "rate": ("thing", "unit", "per"),
        "percent": ("kind", "subject", "of"), "fraction": ("thing", "owner"), "rest": ("thing",)}
def nrm(x):
    if x is None: return None
    x = str(x).lower().strip(); w = x.split()[-1] if x.split() else x
    for suf, rep in (("ies", "y"), ("es", ""), ("s", "")):
        if w.endswith(suf) and len(w) > 3 and not w.endswith("ss"): return w[: -len(suf)] + rep
    return w
ok = n = 0
for ty, g, ws in R:
    for s in ws:
        rs = [r for r in relations(s) if r["type"] == ty]
        good = any((ty == "rest" or abs(float(r.get("value") or 0) - g["value"]) < 1e-3) and all(nrm(r.get(f)) == nrm(g.get(f)) for f in KEYS[ty]) for r in rs)
        n += 1; ok += good
        if not good:
            print("X", s, [{k: (str(v) if k == "value" else v) for k, v in r.items() if k not in ("i", "sent")} for r in relations(s)])
print("wordings %d exact %d" % (n, ok))
