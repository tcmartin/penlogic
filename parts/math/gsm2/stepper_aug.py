"""Rewordings of dev-train problems (normalise/data/pairs_*.jsonl) as extra training problems with
the original worked solution. Writes gsm2/gen_data/reword_train.jsonl (id, question, solution, answer)."""
import sys, json
sys.path.insert(0, "gsm2")
from data import load
tr = {x["id"]: x for x in load("train")}
idx = {x["id"]: k for k, x in enumerate(load("train"))}
n = 0
with open("gsm2/gen_data/reword_train.jsonl", "w") as fh:
    for p in ("normalise/data/pairs_0.jsonl", "normalise/data/pairs_1.jsonl"):
        for l in open(p):
            r = json.loads(l)
            x = tr.get(r["id"])
            if x is None or idx[r["id"]] >= 5000:
                continue
            fh.write(json.dumps({"id": r["id"] + "-rw%d" % r.get("k", 0), "question": r["question"], "solution": x["solution"], "answer": x["answer"]}) + "\n")
            n += 1
print("rewordings kept", n)
