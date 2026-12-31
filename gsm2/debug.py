import sys
sys.path.insert(0, "gsm2")
from data import load
from fractions import Fraction
from solver import prepare, candidates, show
from gold import to_program, show as gshow
import json, os
split, start, N = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
w = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else {}
w = w.get("w", w)
only_fail = os.environ.get("FAIL")
for x in load(split)[start:start + N]:
    prob = prepare(x["question"])
    c = candidates(prob, w)
    g = Fraction(x["answer"])
    vals = []
    for s, nd, rf in c:
        if nd.val not in [v for v, _, _ in vals]:
            vals.append((nd.val, s, show(nd)))
    ok = any(v == g for v, _, _ in vals)
    if only_fail and ok: continue
    _, gp = to_program(x["question"], x["solution"])
    print("#", x["id"], "gold", x["answer"], "OK" if ok else "MISS", "tgt", prob["target"])
    print(x["question"])
    print("  gold:", " ".join(gshow(s) for s in gp) if gp else None)
    for i, q in enumerate(prob["quants"]):
        print("  Q%d %s %s noun=%s cls=%s den=%s/%s%s" % (i, float(q["val"]), q["kind"] + ("%" if q["pct"] else ""), q["noun"], q["cls"], q["den"], q["den_cls"], " elided" if q.get("elided") else ""))
    for v, s, e in vals[:4]:
        print("   cand %s %.2f %s" % (float(v), s, e))
