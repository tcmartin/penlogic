"""Re-apply the current rule modules and answer rule to saved search outputs (dev only).
usage: redecide.py MODEL.json SPLIT PRED1.jsonl [PRED2 ...]"""
import sys, json, os, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from fractions import Fraction
import solver
from data import load
from run import rule_answers, decide_row
M = json.load(open(sys.argv[1])); solver.OPTS.clear(); solver.OPTS.update(M["opts"])
items = {x["id"]: x for x in load(sys.argv[2])}
rows = [json.loads(l) for f in sys.argv[3:] for l in open(f)]
by = collections.defaultdict(lambda: [0, 0]); a = c = 0
for r in rows:
    x = items[r["id"]]
    r["rules"] = rule_answers(solver.prepare(x["question"]))
    decide_row(r, x["question"], M)
    if r["pred"] is not None:
        ok = Fraction(r["pred"]) == Fraction(x["answer"])
        a += 1; c += ok; by[r["how"]][0] += 1; by[r["how"]][1] += ok
n = len(rows)
print("n=%d answered=%d correct=%d accuracy=%.1f%% precision=%s" % (n, a, c, 100 * c / n, "%.1f%%" % (100 * c / a) if a else "-"))
for k, v in sorted(by.items()): print("  %-16s answered %4d correct %4d" % (k, v[0], v[1]))
