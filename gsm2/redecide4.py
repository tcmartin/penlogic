"""Freeze-3 decisions plus formal2: as an agreement gate, or answering alone.
usage: redecide4.py PATTERNS SPLIT PRED.jsonl"""
import sys, json, collections
sys.path.insert(0, "gsm2")
from fractions import Fraction
from data import load
from solver import prepare
import formal2
formal2.PATTERNS.update(sys.argv[1].split(","))
items = {x["id"]: x for x in load(sys.argv[2])}
ok = lambda a, b: a is not None and b is not None and Fraction(a) == Fraction(b)
rows = [json.loads(l) for l in open(sys.argv[3])]
res = collections.Counter()
for r in rows:
    x = items[r["id"]]
    fv = formal2.forced_value(prepare(x["question"]))
    base = r["pred"]
    res["base_a"] += base is not None; res["base_c"] += ok(base, x["answer"])
    gate = base
    if base is None and fv is not None and (ok(fv, r["models"][0]["pred"]) or any(ok(fv, v) for v in r.get("rules", {}).values())):
        gate = str(fv)
    res["gate_a"] += gate is not None; res["gate_c"] += ok(gate, x["answer"])
    alone = base if base is not None else (str(fv) if fv is not None else None)
    res["alone_a"] += alone is not None; res["alone_c"] += ok(alone, x["answer"])
    if fv is not None:
        res["fv"] += 1; res["fv_right"] += ok(fv, x["answer"])
        if base is not None and not ok(fv, base):
            res["fv_conflicts_base"] += 1
print(sys.argv[1], dict(res))
