"""Accuracy from per-continuation bits: acc uses total bits, acc_norm uses bits per byte."""
import json, sys
from collections import defaultdict
def load(path):
    return {str(json.loads(l)["id"]): json.loads(l) for l in open(path)}
def score(task, items_path, out_path):
    items = [json.loads(l) for l in open(items_path)]
    out = load(out_path)
    if task == "winogrande":
        groups = defaultdict(dict)
        for it in items:
            q, j = str(it["id"]).strip('"').split("-")
            o = out.get(str(it["id"])) or out.get(json.dumps(it["id"]))
            if o: groups[q][int(j)] = (o["bits"][0], it["label"])
        acc = [min(g, key=lambda j: g[j][0]) == g[0][1] for g in groups.values() if len(g) == 2]
        return dict(n=len(acc), acc=sum(acc) / len(acc))
    if task == "lambada":
        b = [out[str(it["id"])]["bits"][0] for it in items if str(it["id"]) in out]
        n = [out[str(it["id"])]["bytes"][0] for it in items if str(it["id"]) in out]
        return dict(n=len(b), bits_per_byte_last_word=sum(b) / sum(n))
    acc = accn = n = 0
    for it in items:
        o = out.get(str(it["id"]))
        if not o: continue
        n += 1
        acc += min(range(len(o["bits"])), key=lambda j: o["bits"][j]) == it["label"]
        accn += min(range(len(o["bits"])), key=lambda j: o["bits"][j] / max(o["bytes"][j], 1)) == it["label"]
    return dict(n=n, acc=acc / n, acc_norm=accn / n)
if __name__ == "__main__":
    print(json.dumps(score(sys.argv[1], sys.argv[2], sys.argv[3])))
