"""Merge candidate pools by task key (e.g. search/retrieval pool + sketch-only pool).
usage: python3.12 merge_pools.py OUT.jsonl IN1.jsonl IN2.jsonl ..."""
import json
import sys

out, ins = sys.argv[1], sys.argv[2:]
recs = {}
order = []
for p in ins:
    for line in open(p):
        r = json.loads(line)
        if r["key"] not in recs:
            recs[r["key"]] = r
            order.append(r["key"])
        else:
            have = {c["code"] for c in recs[r["key"]]["cands"]}
            recs[r["key"]]["cands"] += [c for c in r["cands"] if c["code"] not in have]
            recs[r["key"]]["cpu"] = recs[r["key"]].get("cpu", 0) + r.get("cpu", 0)
with open(out, "w") as fh:
    for k in order:
        fh.write(json.dumps(recs[k]) + "\n")
print(len(order), "tasks")
