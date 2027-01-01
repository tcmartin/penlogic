"""Precision of the formal check: how often the value the constraints force is the right answer.
usage: test_formal.py SPLIT START END [SHOW]"""
import sys, collections
sys.path.insert(0, "gsm2")
from fractions import Fraction
from data import load
from solver import prepare
from formal import forced_value, build, NoModel
from state import annotate
C = collections.Counter(); bad = []
for x in load(sys.argv[1])[int(sys.argv[2]):int(sys.argv[3])]:
    p = prepare(x["question"])
    try:
        build(p)
    except NoModel as e:
        C["nomodel:" + str(e).split()[0]] += 1
        continue
    fv = forced_value(p)
    if fv is None:
        C["not forced"] += 1; continue
    ok = fv == Fraction(x["answer"]); C["forced"] += 1; C["right"] += ok
    if not ok: bad.append((x, fv, annotate(p)))
print(dict(C))
for x, fv, st in bad[:int(sys.argv[4]) if len(sys.argv) > 4 else 0]:
    print("#", fv, "gold", x["answer"], "|", x["question"][:240]); print("   ", [(e["owner"], e["event"], e["other"]) for e in st["ann"]], st["qent"])
