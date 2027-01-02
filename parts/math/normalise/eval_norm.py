"""Freeze-4 on the reworded held-out set, reading raw or normalised text. Counts only.
usage: eval_norm.py MODEL.json DOMAIN MIN_CONF [LIMIT]"""
import sys, json, gzip, collections
sys.path.insert(0, "gsm2"); sys.path.insert(0, "normalise")
from fractions import Fraction
import run as R, solver
from normalise import normalise
M = json.load(open(sys.argv[1])); dom = sys.argv[2]; mc = float(sys.argv[3])
solver.OPTS.clear(); solver.OPTS.update(M["opts"])
models = [json.load(gzip.open(f, "rt"))["w"] for f in M["weights"]]
rows = [json.loads(l) for l in open("gsm2/reworded/reworded.jsonl")]
if len(sys.argv) > 4: rows = rows[:int(sys.argv[4])]
ok = lambda a, b: a is not None and Fraction(a) == Fraction(b)
C = collections.Counter()
for r in rows:
    t, conf = normalise(r["question"], dom)
    C["changed"] += t != r["question"]
    if conf < mc:
        t = r["question"]
    out = R.answer_item(t, M, models)
    if out["pred"] is not None:
        C["answered"] += 1; C["right"] += ok(out["pred"], r["answer"]); C["how:" + str(out["how"])] += 1
print(sys.argv[1:], "n", len(rows), dict(C))
