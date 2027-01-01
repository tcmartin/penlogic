"""frameform2 on a set: forced / right, refusal reasons; dev-train wrong ids listed.
usage: eval_ff2.py SET START END [EXT]   SET: train | check | reworded (reworded: counts only)"""
import sys, json, collections
sys.path.insert(0, "gsm2")
from fractions import Fraction
import frameform2 as F
from data import load
if len(sys.argv) > 4 and sys.argv[4] != "-":
    F.EXT.update(sys.argv[4].split(","))
which, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
items = [json.loads(l) for l in open("gsm2/reworded/reworded.jsonl")] if which == "reworded" else load(which)
items = items[a:b]
C = collections.Counter(); R = collections.Counter(); bad = []; good = []
for x in items:
    try:
        val, sig = F.formalise(x["question"])
        if val is None:
            R["not forced"] += 1; continue
    except F.Refuse as e:
        R[str(e).split(":")[0]] += 1; continue
    except Exception as e:
        R["error " + type(e).__name__] += 1; continue
    C["formalised"] += 1
    v = F.forced_value(x["question"])
    if v is None:
        R["failed swap or not integer"] += 1; continue
    ok = v == Fraction(x["answer"]); C["forced"] += 1; C["right"] += ok
    if which == "train":
        (good if ok else bad).append(x["id"])
print(which, a, b, dict(C))
print("  refusals:", R.most_common(14))
if which == "train":
    print("  wrong:", bad[:40]); print("  right:", good[:40])
