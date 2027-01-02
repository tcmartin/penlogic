"""formal2 on rows that have the frozen search's answers: forced, right, agreeing with the search.
usage: gate_formal2.py PATTERNS SPLIT ROWS.jsonl   (tune: tune_X.jsonl; dev-check: pred_freeze3_check.jsonl)"""
import sys, json, collections
sys.path.insert(0, "gsm2")
from fractions import Fraction
from data import load
from solver import prepare
import formal2
formal2.PATTERNS.update(set() if sys.argv[1] == "-" else sys.argv[1].split(","))
items = {x["id"]: x for x in load(sys.argv[2])}
ok = lambda a, b: a is not None and b is not None and Fraction(a) == Fraction(b)
C = collections.Counter()
for l in open(sys.argv[3]):
    r = json.loads(l)
    x = items[r["id"]]
    fv = formal2.forced_value(prepare(x["question"]))
    if fv is None:
        continue
    C["forced"] += 1; C["right"] += ok(fv, x["answer"])
    sp = r["models"][0]["pred"]
    if ok(fv, sp):
        C["agree"] += 1; C["agree_right"] += ok(fv, x["answer"])
print(sys.argv[1], sys.argv[2], dict(C))
