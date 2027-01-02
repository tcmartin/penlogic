"""Choose dev-train problems (never tune, dev-check or the reworded check set) to be reworded
as training pairs: every one the strict formaliser covers, plus random ones."""
import sys, json, random
sys.path.insert(0, "gsm2")
from data import load
from solver import prepare
import formal2
formal2.PATTERNS.update(["unit", "guards", "fixes"])
items = load("train")[:5000]
covered = [x for x in items if formal2.forced_value(prepare(x["question"])) is not None]
ids = {x["id"] for x in covered}
rest = [x for x in items if x["id"] not in ids]
random.Random(1).shuffle(rest)
pick = covered + rest[:1200 - len(covered)]
random.Random(2).shuffle(pick)
for k, part in enumerate((pick[:600], pick[600:])):
    with open("normalise/data/pairs_input_%d.jsonl" % k, "w") as f:
        for x in part:
            f.write(json.dumps({"id": x["id"], "question": x["question"], "answer": x["answer"]}) + "\n")
print(len(covered), len(pick))
