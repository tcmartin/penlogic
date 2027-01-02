"""Compare GPU search results with the CPU search restricted to the same ops."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gpu import gsearch, tdsl
from arcsolve import search as cs
from arcsolve.transforms import build
from arcsolve.g import G
names = [n for n, f in tdsl.OPS]
TF = [(n, f) for n, f in build() if n in names]
tasks = gsearch.load(sys.argv[1], int(sys.argv[2]))
dev = sys.argv[3]
found, ev = gsearch.search(tasks, dev, 2)
agree = dis = 0
for t, f in zip(tasks, found):
    cs.reset_memo()
    r = cs.search([G(p["input"]) for p in t["train"]], [G(p["output"]) for p in t["train"]], [G(p["input"]) for p in t["test"]],
                  budget=30, max_depth=2, transforms=TF)
    a, b = f is not None, len(r) > 0
    if a == b:
        agree += 1
    else:
        dis += 1
        print("disagree", t["id"], f, [x[1] for x in r[:3]])
print("agree", agree, "disagree", dis)
