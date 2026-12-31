"""Add verifier results to tune rows. usage: add_verify.py ROWS.jsonl"""
import sys, json
sys.path.insert(0, "gsm2")
from data import load
from solver import prepare
from verify import check
items = {x["id"]: x for x in load("train")}
rows = [json.loads(l) for l in open(sys.argv[1])]
for r in rows:
    e = r["models"][0]["expr"]
    if e:
        vf, va = check(e, prepare(items[r["id"]]["question"]))
        r["vfail"], r["vapplied"] = len(vf), va
with open(sys.argv[1], "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print("ok", len(rows))
