"""Score the rule modules alone on a split (dev-train while building them)."""
import sys, collections
sys.path.insert(0, "gsm2")
from fractions import Fraction
from data import load
from solver import prepare
from run import rule_answers
split = sys.argv[1]
C = collections.Counter(); a = c = 0
for x in load(split):
    r = rule_answers(prepare(x["question"]))
    if not r: continue
    vals = set(r.values())
    if len(vals) != 1:
        C["disagree"] += 1; continue
    a += 1; ok = Fraction(vals.pop()) == Fraction(x["answer"]); c += ok
    for k in r: C[k + ("_ok" if ok else "_bad")] += 1
print(split, "rules answered", a, "correct", c, dict(C))
