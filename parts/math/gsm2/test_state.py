"""Check the world-state annotator: simulated answers on dev-train, and sample annotations."""
import sys, collections
sys.path.insert(0, "gsm2")
from fractions import Fraction
from data import load
from solver import prepare
from state import annotate, simulate
items = load(sys.argv[1])[int(sys.argv[2]):int(sys.argv[3])]
a = c = 0; bad = []
for x in items:
    p = prepare(x["question"])
    r = simulate(p)
    if r is None: continue
    a += 1; ok = r == Fraction(x["answer"]); c += ok
    if not ok: bad.append((x, r, annotate(p)))
print("simulated", a, "correct", c)
for x, r, st in bad[:int(sys.argv[4]) if len(sys.argv) > 4 else 0]:
    print("#", r, "gold", x["answer"], "|", x["question"][:250]); print("   ", [(e["owner"], e["event"], e["other"], e["thing"]) for e in st["ann"]], "q:", st["qent"])
