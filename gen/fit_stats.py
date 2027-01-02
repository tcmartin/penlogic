"""Run the cell-tree fitter over tasks and count the features used by trees that were right on the test
pair (used to learn a split-preference order: library learning for the fitter).

    python3 -S gen/fit_stats.py OUT.json TASKS.jsonl [TASKS ...]      (generated tasks, train split only)
"""
import json, sys, time
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arcsolve import fit
from arcsolve.g import G
from gen.make import HELD

used, seen = Counter(), Counter()
n = good = 0


def walk(nd, acc):
    if nd[0] == "split":
        acc.append(nd[1])
        walk(nd[3], acc)
        walk(nd[4], acc)


for path in sys.argv[2:]:
    for line in open(path):
        d = json.loads(line)
        if d.get("gen") in HELD:
            continue
        tin = [G(e["input"]) for e in d["train"]]
        tout = [G(e["output"]) for e in d["train"]]
        if not all(len(a) == len(b) and len(a[0]) == len(b[0]) for a, b in zip(tin, tout)):
            continue
        feats = [fit.features(a) for a in tin]
        F = [f for fs in feats for f in fs]
        Y = [v for b in tout for r in b for v in r]
        tr = fit.fit_tree(F, Y, time.process_time() + 2)
        n += 1
        if tr is None:
            continue
        ok = all(fit._apply(tr, G(e["input"]), fit.features(G(e["input"]))) == G(e["output"]) for e in d["test"])
        acc = []
        walk(tr.node, acc)
        for j in set(acc):
            seen[j] += 1
            used[j] += ok
        good += ok
names = fit._names()
stats = {names[j]: [used[j], seen[j]] for j in seen}
Path(sys.argv[1]).write_text(json.dumps(stats))
print(n, "same-shape tasks,", good, "trees right on test")
for j, c in sorted(seen.items(), key=lambda kv: -used[kv[0]])[:25]:
    print(f"  {names[j]:8s} right {used[j]:4d} of {c:4d}")
