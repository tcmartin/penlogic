"""math-freeze-5 components on one set: freeze-4 on the raw text, freeze-4 on the canonical rewrite
(structure-freeze-2 canon.py), the structure roleform (freeze-2) and frameform2. Saves per-id outputs
(no problem text) and prints counts only.
usage: run5.py SET START END OUT.json    SET: check | test | reworded | heldout5 | train"""
import sys, os, json, gzip, collections
from fractions import Fraction
sys.path.insert(0, "gsm2")
VEND = os.path.join(os.getcwd(), "vendor", "nnstruct-freeze2")
sys.path.insert(0, os.path.join(VEND, "downstream"))
import run as R, solver
import frameform2
from canon import canonical
import roleform
from data import load
which, a, b, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
if which == "reworded":
    items = [json.loads(l) for l in open("gsm2/reworded/reworded.jsonl")]
elif which.startswith("heldout"):
    items = [json.loads(l) for l in open("gsm2/%s/reworded_test.jsonl" % which)]
else:
    items = load(which)
items = items[a:b]
M = json.load(open("gsm2/model_freeze4.json"))
solver.OPTS.clear(); solver.OPTS.update(M["opts"])
models = [json.load(gzip.open(f, "rt"))["w"] for f in M["weights"]]
INFO = {}
def f4(q):
    try:
        o = R.answer_item(q, M, models)
        INFO["how"], INFO["conf"] = o.get("how"), o.get("conf")
        return o["pred"]
    except Exception:
        INFO["how"], INFO["conf"] = None, None
        return None
def safe(fn, q):
    try:
        v = fn(q)
        return None if v is None else str(v)
    except Exception:
        return None
res = {}
for x in items:
    q = x["question"]
    r = {"gold": str(x["answer"])}
    r["f4"] = f4(q)
    r["how"], r["conf"] = INFO.get("how"), INFO.get("conf")
    try:
        c, n = canonical(q)
    except Exception:
        c, n = q, 0
    r["canon_n"] = n
    r["f4c"] = f4(c) if n > 0 and r["f4"] is None else None
    r["role"] = safe(roleform.forced_value, q)
    r["ff2"] = safe(frameform2.forced_value, q)
    res[x["id"]] = r
json.dump(res, open(out, "w"))
ok = lambda p, g: p is not None and Fraction(p) == Fraction(g)
C = collections.Counter()
for r in res.values():
    for k in ("f4", "f4c", "role", "ff2"):
        C[k + "_ans"] += r[k] is not None; C[k + "_ok"] += ok(r[k], r["gold"])
print(which, a, b, "n", len(res), dict(sorted(C.items())))
