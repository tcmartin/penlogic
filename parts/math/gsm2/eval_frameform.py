"""Forced / right counts of frameform on a set; refusal reasons; optional agreement with saved search answers.
usage: eval_frameform.py EXTS SET [START END]   SET: train | tune | check | reworded | var_tune
Reworded problems are never printed."""
import sys, json, collections
sys.path.insert(0, "gsm2")
from fractions import Fraction
import frameform as F
F.EXT.update(set() if sys.argv[1] == "-" else sys.argv[1].split(","))
from data import load
which = sys.argv[2]
if which == "reworded":
    items = [json.loads(l) for l in open("gsm2/reworded/reworded.jsonl")]
elif which == "var_tune":
    items = [json.loads(l) for l in open("gsm2/gen_data/var_tune.jsonl")]
elif which == "tune":
    items = load("train")[5000:5983]
else:
    items = load(which)
if len(sys.argv) > 4:
    items = items[int(sys.argv[3]):int(sys.argv[4])]
C = collections.Counter(); R = collections.Counter(); bad = []
for x in items:
    try:
        v = F.solve(x["question"])
        if v is None or v < 0:
            R["not forced"] += 1; continue
    except F.Refuse as e:
        R[str(e).split(":")[0]] += 1; continue
    except Exception as e:
        R["error " + type(e).__name__] += 1; continue
    ok = v == Fraction(x["answer"])
    C["forced"] += 1; C["right"] += ok
    if not ok and which in ("train",):
        bad.append((x["id"], str(v), x["answer"]))
print(sys.argv[1], which, len(items), dict(C))
print("  refusals:", R.most_common(12))
if bad and which == "train":
    print("  wrong:", bad[:30])
