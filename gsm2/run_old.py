"""Score the frozen math-freeze-1 GSM8K solver (gsm_solver.py) on a gsm2 split."""
import json, sys, os
sys.path.insert(0, "."); sys.path.insert(0, "gsm2")
from data import load
from grade import gsm_correct
from gsm_solver import load_model, solve
split = sys.argv[1]
model, thr = load_model("gsm_weights.json")
rows = []
for x in load(split):
    ans, conf, expr = solve(x["question"], model, thr)
    ok = ans is not None and gsm_correct(ans, x["answer"])
    rows.append({"id": x["id"], "pred": ans, "correct": ok})
a = sum(r["pred"] is not None for r in rows); c = sum(r["correct"] for r in rows)
print("old solver %s: n=%d answered=%d correct=%d precision=%s" % (split, len(rows), a, c, "%.1f%%" % (100*c/a) if a else "-"))
json.dump(rows, open("gsm2/results/old_%s.json" % split, "w"))
