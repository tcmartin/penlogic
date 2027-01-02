"""Run penlogic-math's formal2 (freeze-4 patterns) and the full math-freeze-4 on raw and on
canonicalised problems. Runs under penlogic-math's venv (z3) from its folder; reads its code,
changes nothing there. Prints counts only and saves per-id answers (no text).
usage: run_math.py RAW.jsonl CANON.jsonl OUT.json [full]"""
import sys, os, json, collections
from fractions import Fraction
sys.argv[1:4] = [os.path.abspath(a) for a in sys.argv[1:4]]
os.chdir("/home/trevor/Projects/Research/penlogic-math")
sys.path.insert(0, "gsm2")
from solver import prepare
import formal2
raw = [json.loads(l) for l in open(sys.argv[1])]
can = {r["id"]: r for r in (json.loads(l) for l in open(sys.argv[2]))}
full = len(sys.argv) > 4 and sys.argv[4] == "full"
ok = lambda a, b: a is not None and Fraction(a) == Fraction(b)
C = collections.Counter(); out = {}
M = models = R = None
if full:
    import gzip, run as R, solver
    M = json.load(open("gsm2/model_freeze4.json"))
    solver.OPTS.clear(); solver.OPTS.update(M["opts"])
    models = [json.load(gzip.open(f, "rt"))["w"] for f in M["weights"]]
for r in raw:
    c = can[r["id"]]
    res = {}
    for tag, q in (("raw", r["question"]), ("canon", c["question"])):
        formal2.PATTERNS.clear(); formal2.PATTERNS.update(["unit", "guards", "fixes"])
        try:
            fv = formal2.forced_value(prepare(q))
        except Exception:
            fv = None
        fv = None if fv is None else str(fv)
        res["f2_" + tag] = fv
        C["f2_%s_forced" % tag] += fv is not None; C["f2_%s_right" % tag] += ok(fv, r["answer"])
        if full and (tag == "raw" or c["n"] > 0):
            try:
                o = R.answer_item(q, M, models)
                p = o["pred"]
            except Exception:
                p = None
            res["f4_" + tag] = p
            C["f4_%s_answered" % tag] += p is not None; C["f4_%s_right" % tag] += ok(p, r["answer"])
    if full:
        a = res.get("f4_raw"); b = res.get("f4_canon") if c["n"] > 0 else None
        comb = a if a is not None else b
        C["f4_raw_then_canon_answered"] += comb is not None; C["f4_raw_then_canon_right"] += ok(comb, r["answer"])
    a, b = res["f2_raw"], res["f2_canon"]
    comb = a if a is not None else b
    C["f2_raw_then_canon_forced"] += comb is not None; C["f2_raw_then_canon_right"] += ok(comb, r["answer"])
    C["rewritten"] += c["n"] > 0
    out[r["id"]] = res
print("n", len(raw), dict(sorted(C.items())), flush=True)
json.dump(out, open(sys.argv[3], "w"))
