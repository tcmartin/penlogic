"""Pairs (reworded -> original) from the dev-train rewordings, and the canonical text."""
import sys, json
sys.path.insert(0, "gsm2")
from data import load
orig = {x["id"]: x for x in load("train")[:5000]}
n = 0
with open("normalise/data/gsm_pairs.jsonl", "w") as f:
    for part in ("normalise/data/pairs_0.jsonl", "normalise/data/pairs_1.jsonl"):
        for l in open(part):
            r = json.loads(l)
            f.write(json.dumps({"id": r["id"], "k": r["k"], "src": r["question"], "tgt": orig[r["id"]]["question"],
                                "answer": r["answer"]}) + "\n")
            n += 1
with open("normalise/data/gsm_canon.txt", "w") as f:
    for x in orig.values():
        f.write(x["question"].replace("\n", " ") + "\n")
print("pairs", n)
