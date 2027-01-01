"""Recompute the ff2 column of a run5 results file with the current frameform2. Counts only.
usage: ff2_update.py SET RESULTS.json"""
import sys, json
sys.path.insert(0, "gsm2")
import frameform2
from data import load
which, path = sys.argv[1], sys.argv[2]
if which == "reworded":
    items = [json.loads(l) for l in open("gsm2/reworded/reworded.jsonl")]
elif which == "heldout5":
    items = [json.loads(l) for l in open("gsm2/heldout5/reworded_test.jsonl")]
else:
    items = load(which)
R = json.load(open(path))
for x in items:
    if x["id"] in R:
        try:
            v = frameform2.forced_value(x["question"])
        except Exception:
            v = None
        R[x["id"]]["ff2"] = None if v is None else str(v)
json.dump(R, open(path, "w"))
print("updated", len(R))
