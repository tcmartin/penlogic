"""Precision of formal2 on the number-swapped variants (answers known by construction).
usage: var_formal2.py PATTERNS OUT.jsonl [LIMIT]"""
import sys, json, collections
sys.path.insert(0, "gsm2")
from fractions import Fraction
from solver import prepare
import formal2
formal2.PATTERNS.update(set() if sys.argv[1] == "-" else sys.argv[1].split(","))
lim = int(sys.argv[3]) if len(sys.argv) > 3 else None
C = collections.Counter(); src = collections.defaultdict(lambda: [0, 0])
with open(sys.argv[2], "w") as f:
    for k, l in enumerate(open(sys.argv[4] if len(sys.argv) > 4 else "gsm2/gen_data/var_k4.jsonl")):
        if lim and k >= lim: break
        v = json.loads(l)
        fv = formal2.forced_value(prepare(v["question"]))
        if fv is None: continue
        ok = fv == Fraction(v["answer"])
        C["forced"] += 1; C["right"] += ok
        src[v["orig"]][0] += 1; src[v["orig"]][1] += ok
        f.write(json.dumps({"orig": v["orig"], "q": v["question"], "gold": v["answer"], "fv": str(fv), "ok": ok}) + "\n")
print(sys.argv[1], dict(C), "sources", len(src), "sources all right", sum(1 for a, b in src.values() if a == b))
