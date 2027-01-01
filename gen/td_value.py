"""Learn a value for partial programs with TD(0), reward 1 for "reproduces every train pair".

    python3 -S gen/td_value.py OUT.json BUDGET DEPTH TASKS.jsonl [...] [--dev]

Search trees are recorded on train-split generated tasks (and development tasks with --dev, never the
holdout): every partial program kept for expansion, with coarse features of its train outputs (shape
match, share of cells already right, needed colours present, last transform). Values are tabular over
those features, with a back-off key without the last transform. TD(0): V(s) <- V(s) + a (r + g max_c V(c) - V(s)),
r = 1 at a solution, swept until stable; only expanded nodes are used as targets (an unexpanded node's
value is unknown, not zero).
"""
import json, sys, time
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arcsolve import search
from arcsolve.transforms import TRANSFORMS
from arcsolve.g import G
import arc_eval
from gen.make import HELD

out, budget, depth = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
files = [a for a in sys.argv[4:] if not a.startswith("--")]
if "--learn" in sys.argv:        # merge recorded trees (files are tree dumps) and learn
    trees = []
    for f in files:
        for key, expanded, sols in json.loads(Path(f).read_text()):
            trees.append(({tuple(k.split("\x1f")) if k else (): tuple(v) for k, v in key},
                          {tuple(e.split("\x1f")) if e else () for e in expanded},
                          {tuple(x.split("\x1f")) if x else () for x in sols}))
    files = []
tasks = []
for f in files:
    tasks += [json.loads(l) for l in open(f) if json.loads(l).get("gen") not in HELD]
if "--dev" in sys.argv:
    tasks += [json.loads(Path(p).read_text()) for s, p in arc_eval.tasks(["arc1", "arc2new"], "dev")]
search.VALUE = {}
if "--learn" not in sys.argv:
    trees = []
t0 = time.process_time()
for i, d in enumerate(tasks):
    tin = [G(e["input"]) for e in d["train"]]
    tout = [G(e["output"]) for e in d["train"]]
    qs = [G(e["input"]) for e in d["test"]]
    search.reset_memo()
    rec = []
    sols = search.search(tin, tout, qs, budget=budget, max_depth=depth, transforms=TRANSFORMS, record=rec)
    key = {}
    expanded = set()
    for pth, k in rec:
        if k == "expanded":
            expanded.add(pth)
        else:
            key[pth] = k
    trees.append((key, expanded, {tuple(s[1]) for s in sols}))
    if (i + 1) % 100 == 0:
        print(i + 1, "tasks", round(time.process_time() - t0), "CPU-s", flush=True)

if "--record" in sys.argv:
    enc = lambda p: "\x1f".join(p)
    Path(out).write_text(json.dumps(list([[[enc(k), list(v)] for k, v in key.items()], [enc(e) for e in ex], [enc(x) for x in so]]
                                         for key, ex, so in trees)))
    print(len(trees), "trees recorded")
    sys.exit()
V = defaultdict(float)
alpha, gamma = 0.1, 0.9
for sweep in range(30):
    delta = 0.0
    for key, expanded, sols in trees:
        children = defaultdict(list)
        for pth in list(key) + list(sols):
            if pth:
                children[pth[:-1]].append(pth)
        for pth, k in key.items():
            if pth in sols:
                target = 1.0
            elif pth in expanded:
                cs = children.get(pth, [])
                target = gamma * max([1.0 if c in sols else V[repr(key[c])] if c in key else 0.0 for c in cs] + [0.0])
            else:
                continue
            for kk in (repr(k), repr(k[:3])):
                d = alpha * (target - V[kk])
                V[kk] += d
                delta = max(delta, abs(d))
    if delta < 1e-4:
        break
Path(out).write_text(json.dumps({k: round(v, 5) for k, v in V.items()}))
print(len(trees), "trees,", sum(len(t[0]) for t in trees), "nodes,", sum(1 for t in trees if t[2]), "solved; sweeps", sweep + 1)
top = sorted(((v, k) for k, v in V.items() if k.count(",") == 2), reverse=True)[:12]
print("back-off values:", top)
