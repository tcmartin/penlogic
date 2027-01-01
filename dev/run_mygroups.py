import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nnstruct import frames, signature
from mygroups import G, G2, G3
if "-2" in sys.argv: G = G2
if "-3" in sys.argv: G = G3
inv = ex = n = 0
verbose = "-v" in sys.argv
for gold, nums, ws in G:
    sigs = []
    for w in ws:
        f = frames(w, main_only=True)
        sg = signature(f); sigs.append(sg)
        roles = {r: (x.get("head") or "").lower() for r, x in (f["roles"].items() if f else [])}
        ok = all(roles.get(r) == v.lower().split()[-1] for r, v in gold.items()) and all(
            abs((f or {"numbers": {}})["numbers"].get(k, -1) - v) < 1e-9 for k, v in nums.items())
        n += 1; ex += ok
        if verbose and not ok:
            print("  X", w, "->", sg)
    i = len(set(sigs)) == 1; inv += i
print("groups %d invariant %d; wordings %d exact %d" % (len(G), inv, n, ex))
