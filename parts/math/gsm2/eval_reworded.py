"""Score formal2 pattern sets (or a whole model) on the reworded check set, counts only.
The reworded problems are never printed: this script reports numbers, nothing else.
usage: eval_reworded.py formal PATTERNS | eval_reworded.py model MODEL.json"""
import sys, json, collections
sys.path.insert(0, "gsm2")
from fractions import Fraction
from solver import prepare
rows = [json.loads(l) for l in open("gsm2/reworded/reworded.jsonl")]
ok = lambda a, b: a is not None and Fraction(a) == Fraction(b)
C = collections.Counter()
if sys.argv[1] == "formal":
    import formal2
    formal2.PATTERNS.update(set() if sys.argv[2] == "-" else sys.argv[2].split(","))
    for r in rows:
        fv = formal2.forced_value(prepare(r["question"]))
        if fv is None: continue
        C["forced"] += 1; C["right"] += ok(fv, r["answer"]); C["forced_" + r["set"]] += 1; C["right_" + r["set"]] += ok(fv, r["answer"])
else:
    import run as R
    import solver, gzip, os
    M = json.load(open(sys.argv[2]))
    solver.OPTS.clear(); solver.OPTS.update(M["opts"])
    models = [json.load(gzip.open(f, "rt"))["w"] for f in M["weights"]]
    for r in rows:
        out = R.answer_item(r["question"], M, models)
        if out["pred"] is None: continue
        C["answered"] += 1; C["right"] += ok(out["pred"], r["answer"]); C["how:" + str(out["how"])] += 1
        C["ok:" + str(out["how"])] += ok(out["pred"], r["answer"])
print(sys.argv[1:], "n", len(rows), dict(C))
