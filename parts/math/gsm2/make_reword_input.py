"""Choose tune and dev-check problems to be reworded (all that formal2 covers, plus random ones)."""
import sys, json, random
sys.path.insert(0, "gsm2")
from data import load
from solver import prepare
import formal2
formal2.PATTERNS.update(["unit", "guards", "fixes"])
pool = [("tune", x) for x in load("train")[5000:5983]] + [("check", x) for x in load("check")]
forced = [(s, x) for s, x in pool if formal2.forced_value(prepare(x["question"])) is not None]
ids = {x["id"] for _, x in forced}
rest = [p for p in pool if p[1]["id"] not in ids]
random.Random(0).shuffle(rest)
pick = forced + rest[:420 - len(forced)]
with open("gsm2/reworded/input.jsonl", "w") as f:
    for s, x in pick:
        f.write(json.dumps({"id": x["id"], "set": s, "question": x["question"], "answer": x["answer"]}) + "\n")
print(len(forced), len(pick))
