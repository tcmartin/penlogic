import sys, time, collections
sys.path.insert(0, "gsm2")
from data import load
from fractions import Fraction
from solver import prepare, candidates, show
split = sys.argv[1]; N = int(sys.argv[2]); K = int(sys.argv[3]) if len(sys.argv) > 3 else 6
items = load(split)[:N]
C = collections.Counter(); t0 = time.process_time(); slow = []
for x in items:
    t1 = time.process_time()
    prob = prepare(x["question"])
    c = candidates(prob, {}, K=K)
    dt = time.process_time() - t1
    if dt > 2: slow.append((round(dt,1), x["id"], len(prob["quants"])))
    g = Fraction(x["answer"])
    vals = {nd.val for s, nd, rf in c}
    C["n"] += 1
    if c: C["has"] += 1
    if g in vals: C["oracle"] += 1
    if len(vals) == 1:
        C["unique"] += 1
        if g in vals: C["unique_ok"] += 1
    C["tgt_known"] += prob["target"]["dims"] is not None
print(dict(C), "cpu s/item %.2f" % ((time.process_time() - t0) / len(items)))
print("slow", slow[:10])
