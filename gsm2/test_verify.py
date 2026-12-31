import sys, json, collections
sys.path.insert(0, "gsm2")
from data import load
from solver import prepare
from verify import check
rows = [json.loads(l) for l in open(sys.argv[1])]
items = {x["id"]: x for x in load("train")}
C = collections.defaultdict(lambda: [0, 0]); F = collections.Counter()
for r in rows:
    if r.get("pred") is None and not r.get("models"): continue
    expr = r["expr"] if "expr" in r else r["models"][0]["expr"]
    ok = r["correct"] if "correct" in r else (r["models"][0]["pred"] == r["gold"])
    if expr is None: continue
    p = prepare(items[r["id"]]["question"])
    fails, applied = check(expr, p)
    k = ("fail" if fails else "pass") + ("" if applied else "-noapply")
    C[k][0] += 1; C[k][1] += ok
    for f in fails: F[f.split("-Q")[0]] += 1
print(dict(C)); print(F.most_common(10))
