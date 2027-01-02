"""Score one rule module alone. usage: test_module.py MODULE SPLIT [show]
e.g. test_module.py shop train 1  (prints wrong answers; build rules on dev-train only)"""
import sys, importlib
sys.path.insert(0, "gsm2")
from fractions import Fraction
from data import load
from solver import prepare
mod = sys.argv[1]
fn = getattr(importlib.import_module(mod), "solve_" + {"frames": "frame"}.get(mod, mod))
split = sys.argv[2]; show = len(sys.argv) > 3
a = c = 0
for x in load(split):
    r = fn(prepare(x["question"]))
    if r is None: continue
    a += 1; ok = r == Fraction(x["answer"]); c += ok
    if show and not ok:
        print(x["id"], "pred", r, "gold", x["answer"], "|", x["question"][:300])
print(split, mod, "answered", a, "correct", c)
