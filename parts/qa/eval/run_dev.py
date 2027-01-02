"""Run answer() over a dev file (optionally only some types) and grade it, showing wrong answers."""
import json, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nnqa import api
from eval.grade import report

fn, out = sys.argv[1], sys.argv[2]
types = set(sys.argv[3].split(",")) if len(sys.argv) > 3 and sys.argv[3] != "all" else None
items = [json.loads(l) for l in open(fn)]
if types:
    items = [i for i in items if i["type"] in types]
preds = {}
with open(out, "w") as f:
    for it in items:
        t = time.time()
        r = api.answer(it["question"])
        r["id"] = it["id"]
        r["secs"] = round(time.time() - t, 2)
        preds[it["id"]] = r
        f.write(json.dumps(r) + "\n")
report(items, preds, show="all")
