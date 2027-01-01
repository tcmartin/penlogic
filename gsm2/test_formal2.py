"""Coverage and precision of formal2 with chosen patterns.
usage: test_formal2.py PATTERNS(comma or -) SPLIT START END [SHOW]"""
import sys, collections
sys.path.insert(0, "gsm2")
from fractions import Fraction
from data import load
from solver import prepare
import formal2
pats = set() if sys.argv[1] == "-" else set(sys.argv[1].split(","))
formal2.PATTERNS.update(pats)
C = collections.Counter(); bad = []
for x in load(sys.argv[2])[int(sys.argv[3]):int(sys.argv[4])]:
    p = prepare(x["question"])
    fv = formal2.forced_value(p)
    if fv is None:
        continue
    ok = fv == Fraction(x["answer"]); C["forced"] += 1; C["right"] += ok
    if not ok: bad.append((x, fv))
print(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], dict(C))
for x, fv in bad[:int(sys.argv[5]) if len(sys.argv) > 5 else 0]:
    print("#", fv, "gold", x["answer"], "|", x["question"][:220])
