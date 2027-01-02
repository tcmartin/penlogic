"""Role formaliser on GSM8K dev-train problems (the maths agent's development split; visible)."""
import sys, os, time, collections
sys.path.insert(0, "/home/trevor/Projects/Research/penlogic-math/gsm2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data
import roleform as RF
from fractions import Fraction
n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
off = int(sys.argv[2]) if len(sys.argv) > 2 else 0
verbose = "-v" in sys.argv
rows = data.load("train")[off:off + n]
C = collections.Counter(); t0 = time.time()
for r in rows:
    try:
        v = RF.solve(r["question"])
        if v is not None and v < 0:
            v = None
    except RF.Refuse as e:
        C["refuse:" + str(e)] += 1; C["R:" + str(e).split(":")[0]] += 1; v = None
    except Exception as e:
        C["error:" + type(e).__name__] += 1; v = None
    if v is None:
        continue
    ok = v == Fraction(r["answer"])
    C["forced"] += 1; C["right"] += ok
    if verbose and not ok:
        print("WRONG", v, "gold", r["answer"], "|", r["question"])
    if verbose and ok and "-vv" in sys.argv:
        print("RIGHT", v, "|", r["question"])
print("n", len(rows), "forced", C["forced"], "right", C["right"], "%.0fs" % (time.time() - t0))
print(sorted(((k, v) for k, v in C.items() if k.startswith("R:")), key=lambda x: -x[1]))
print(sorted(((k, v) for k, v in C.items() if k.startswith("refuse:")), key=lambda x: -x[1])[:40])
