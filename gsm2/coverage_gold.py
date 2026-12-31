"""How many gold programs fit the search's restrictions (current extractor)."""
import sys, collections
sys.path.insert(0, "gsm2")
from data import load
from gold import to_program
from solver import prepare, make_leaves
C = collections.Counter(); consts = collections.Counter()
items = load("train")[:2000]
for x in items:
    prob, prog = to_program(x["question"], x["solution"])
    if prog is None: C["noparse"] += 1; continue
    p2 = prepare(x["question"])
    leaves, n = make_leaves(p2)
    convs = {float(l.val) for l in leaves if l.desc in ("conv", "c2", "c100")}
    L = []
    def walk(t):
        if t[0] in ("Q", "R", "C"): L.append(t)
        elif t[0] == "neg": walk(t[1])
        else: walk(t[1]); walk(t[2])
    for s in prog: walk(s)
    qs = [l[1] for l in L if l[0] == "Q"]
    cs = [float(l[1]) for l in L if l[0] == "C"]
    unused = len(prob["quants"]) - len(set(qs))
    badc = [c for c in cs if c not in convs and c not in (100, 0.01)]
    C["all_used" if unused == 0 else ("drop1" if unused == 1 else "drop2+")] += 1
    C["const_ok" if not badc else "const_missing"] += 1
    C["reuse" if len(qs) != len(set(qs)) else "noreuse"] += 1
    if unused == 0 and not badc: C["clean"] += 1
    if unused <= 1 and not badc: C["clean_drop1"] += 1
    for c in badc: consts[c] += 1
print(C); print(consts.most_common(20))
